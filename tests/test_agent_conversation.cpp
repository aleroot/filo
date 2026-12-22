#include <catch2/catch_test_macros.hpp>

#include "core/agent/Conversation.hpp"

#include <string>

using core::agent::Conversation;
using core::llm::Message;

namespace {

Message user(std::string text) { return {.role = "user", .content = std::move(text)}; }

} // namespace

TEST_CASE("Every change of the messages is a new revision", "[agent-conversation]") {
    Conversation conversation;
    const auto start = conversation.revision();
    conversation.append(user("a"));
    CHECK(conversation.revision() == start + 1);
    const auto size = conversation.edit([](Conversation::Messages& messages) {
        messages.push_back(user("b"));
        return messages.size();
    });
    CHECK(size == 2);
    CHECK(conversation.revision() == start + 2);
    conversation.invalidate();
    CHECK(conversation.revision() == start + 3);
    // Neither changes the conversation's generation: its turns go on.
    CHECK(conversation.generation() == 0);
}

TEST_CASE("The system prompt and annotations are not revisions", "[agent-conversation]") {
    Conversation conversation;
    conversation.set_system_prompt("first");
    conversation.append(user("a"));
    const auto revision = conversation.revision();
    conversation.set_system_prompt("second");
    conversation.annotate([](Conversation::Messages& messages) {
        messages.back().turn_changes.id = "turn-1";
    });
    CHECK(conversation.revision() == revision);
    REQUIRE(conversation.messages().size() == 2);
    CHECK(conversation.messages().front().role == "system");
    CHECK(conversation.messages().front().content == "second");
    CHECK(conversation.messages().back().turn_changes.id == "turn-1");
}

TEST_CASE("Compacting keeps the system prompt and the conversation's turns", "[agent-conversation]") {
    Conversation conversation;
    conversation.set_system_prompt("system");
    conversation.append(user("a"));
    conversation.append(user("b"));
    const auto revision = conversation.revision();
    conversation.compact("summary of a and b");
    CHECK(conversation.summary() == "summary of a and b");
    REQUIRE(conversation.messages().size() == 1);
    CHECK(conversation.messages().front().content == "system");
    CHECK(conversation.revision() > revision);
    CHECK(conversation.generation() == 0);
}

TEST_CASE("Rewinding and replacing start a new generation", "[agent-conversation]") {
    Conversation conversation;
    conversation.append(user("a"));
    conversation.append(user("b"));
    conversation.rewind_to(1);
    CHECK(conversation.messages().size() == 1);
    CHECK(conversation.generation() == 1);
    // A rewind past the end changes no message, but is still another conversation.
    conversation.rewind_to(5);
    CHECK(conversation.messages().size() == 1);
    CHECK(conversation.generation() == 2);

    const auto revision = conversation.revision();
    conversation.replace({user("loaded")}, "earlier");
    CHECK(conversation.generation() == 3);
    CHECK(conversation.revision() > revision);
    CHECK(conversation.summary() == "earlier");
    REQUIRE(conversation.messages().size() == 1);
    CHECK(conversation.messages().front().content == "loaded");

    conversation.replace();
    CHECK(conversation.messages().empty());
    CHECK(conversation.summary().empty());
}
