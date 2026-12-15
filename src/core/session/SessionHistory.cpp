#include "SessionHistory.hpp"

#include "SessionStore.hpp"

#include <simdjson.h>

#include <algorithm>
#include <iterator>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace core::session {
namespace {

constexpr std::string_view kDataKey = ",\"data\":";

/// A journal record split where ExecutionJournal::append writes it: identity
/// fields first, the payload last. Only the header is searched, so a payload
/// that happens to contain `"actor":` cannot be mistaken for the field.
struct Record {
    std::string_view actor;
    std::string_view event;
    std::string_view data;
};

[[nodiscard]] std::string_view header_field(std::string_view header, std::string_view key) {
    const auto at = header.find(key);
    if (at == std::string_view::npos) return {};
    const auto begin = at + key.size();
    const auto end = header.find('"', begin);
    return end == std::string_view::npos ? std::string_view{} : header.substr(begin, end - begin);
}

[[nodiscard]] std::optional<Record> split(std::string_view line) {
    const auto data = line.find(kDataKey);
    if (data == std::string_view::npos || !line.ends_with('}')) return std::nullopt;
    const auto header = line.substr(0, data);
    const auto begin = data + kDataKey.size();
    return Record{
        .actor = header_field(header, "\"actor\":\""),
        .event = header_field(header, "\"event\":\""),
        .data = line.substr(begin, line.size() - 1 - begin),
    };
}

[[nodiscard]] std::size_t visible_prompts(const std::vector<core::llm::Message>& messages) {
    return static_cast<std::size_t>(std::ranges::count_if(messages, [](const auto& message) {
        return message.role == "user" && !message.synthetic;
    }));
}

struct Replay {
    bool tool_output;
    std::vector<core::llm::Message> conversation;
    std::optional<std::vector<core::llm::Message>> set_aside;
    std::unordered_map<std::string, std::string> tool_results;
    simdjson::dom::parser parser{};

    void accept(std::string_view line) {
        const auto record = split(line);
        if (!record || record->actor != "agent") return;
        const auto event = record->event;
        if (event == "message") {
            auto message = SessionStore::message_from_json(record->data);
            if (!message) return;
            if (tool_output && message->role == "tool" && message->content.empty()
                && record->data.find("\"content_in\":\"tool_result\"") != std::string_view::npos) {
                if (const auto found = tool_results.find(message->tool_call_id);
                    found != tool_results.end()) {
                    message->content = std::move(found->second);
                    tool_results.erase(found);
                }
            }
            conversation.push_back(std::move(*message));
        } else if (event == "tool_result") {
            if (!tool_output) return;
            if (auto result = SessionStore::message_from_json(record->data);
                result && !result->tool_call_id.empty()) {
                tool_results[result->tool_call_id] = std::move(result->content);
            }
        } else if (event == "rewind") {
            // Undo removes the last turn: from the user's last prompt to the
            // end. The count it records is of the history it saw, which a
            // compaction may have shortened, so the turn is found here instead.
            const auto prompt = std::ranges::find_if(conversation.rbegin(), conversation.rend(),
                [](const auto& message) { return message.role == "user" && !message.synthetic; });
            if (prompt != conversation.rend()) {
                conversation.erase(std::prev(prompt.base()), conversation.end());
                return;
            }
            simdjson::dom::element data;
            std::uint64_t removed = 0;
            if (parser.parse_unpadded(record->data).get(data) == simdjson::SUCCESS
                && data["messages_removed"].get(removed) == simdjson::SUCCESS) {
                conversation.resize(conversation.size() - std::min<std::size_t>(removed, conversation.size()));
            }
        } else if (event == "resume") {
            if (!conversation.empty()) return;
            simdjson::dom::element data;
            simdjson::dom::array messages;
            if (parser.parse_unpadded(record->data).get(data) != simdjson::SUCCESS
                || data["messages"].get(messages) != simdjson::SUCCESS) {
                return;
            }
            for (const auto element : messages) {
                if (auto message = SessionStore::message_from_json(simdjson::minify(element))) {
                    conversation.push_back(std::move(*message));
                }
            }
        } else if (event == "detach") {
            set_aside = conversation;
        } else if (event == "reattach" && set_aside) {
            conversation = std::move(*set_aside);
            set_aside.reset();
        }
    }
};

} // namespace

std::vector<core::llm::Message> replay_journal(std::span<const std::string> records,
                                               bool tool_output) {
    Replay replay{.tool_output = tool_output};
    for (const auto& line : records) replay.accept(line);
    return std::move(replay.conversation);
}

SessionData with_recorded_history(SessionData session, const ExecutionJournal& journal,
                                  bool tool_output) {
    if (!journal.has_records(session.session_id)) return session;
    Replay replay{.tool_output = tool_output};
    journal.for_each_record(session.session_id, [&](std::string_view line) { replay.accept(line); });
    auto& recorded = replay.conversation;
    // The journal replaces the file only when it holds at least as many of the
    // user's prompts (a journal begun after the session had run lacks the
    // early ones) and at least as many messages (a failed journal write would
    // otherwise hide a reply the file kept). Prompts are counted rather than
    // compared: compaction shortens the ones it keeps, so they no longer equal
    // what the journal recorded. On the saved sessions this recovered 27 of
    // the 40 compacted ones; the other 13 had journals begun late. A journal
    // that lost a write after a compaction could still pass; requiring the
    // file's last message at the journal's end would catch that, but rejected
    // 161 of 327 healthy sessions, whose file had simply been saved before the
    // journal's last records or ended on an interrupted tool call.
    if (!recorded.empty() && recorded.size() >= session.messages.size()
        && visible_prompts(recorded) >= visible_prompts(session.messages)) {
        session.messages = std::move(recorded);
    }
    return session;
}

} // namespace core::session
