#include <catch2/catch_test_macros.hpp>

#include "core/history/PromptTree.hpp"

#include <vector>

using namespace core::history;

namespace {

PromptHistoryEntry sent(std::string text, std::string session, std::string workspace = "/w",
                        std::string parent = {}) {
    return PromptHistoryEntry{
        .text = std::move(text),
        .session_id = std::move(session),
        .workspace = std::move(workspace),
        .parent_session_id = std::move(parent),
    };
}

PromptHistoryEntry draft(std::string text, std::string session) {
    auto entry = sent(std::move(text), std::move(session));
    entry.kind = PromptKind::Draft;
    return entry;
}

std::vector<std::size_t> entries_of(const std::vector<PromptNode>& nodes) {
    std::vector<std::size_t> result;
    for (const auto& node : nodes) result.push_back(node.entry);
    return result;
}

} // namespace

TEST_CASE("PromptTree lists a thread by its first prompt, follow-ups beneath", "[history][tree]") {
    const std::vector<PromptHistoryEntry> records = {
        sent("first a", "a"),
        sent("first b", "b"),
        sent("second a", "a"),
        sent("third a", "a"),
    };
    const auto forest = build_prompt_tree(records, {});

    REQUIRE(forest.roots.size() == 2);
    // Newest activity first: thread a was used last.
    const auto& a = forest.roots[0];
    CHECK(a.entry == 0);
    CHECK(a.role == PromptRole::Initial);
    CHECK(entries_of(a.children) == std::vector<std::size_t>{2, 3});
    CHECK(a.children[0].role == PromptRole::FollowUp);
    CHECK(a.prompt_count == 3);
    CHECK(a.latest == 3);
    CHECK(forest.roots[1].entry == 1);
    CHECK(forest.roots[1].children.empty());
    CHECK(forest.prompt_count == 4);
}

TEST_CASE("PromptTree puts a fork under its parent, where it branched", "[history][tree]") {
    const std::vector<PromptHistoryEntry> records = {
        sent("parent first", "p"),
        sent("parent second", "p"),
        sent("fork first", "f", "/w", "p"),
        sent("parent third", "p"),
        sent("fork second", "f", "/w", "p"),
    };
    const auto forest = build_prompt_tree(records, {});

    REQUIRE(forest.roots.size() == 1);
    const auto& root = forest.roots[0];
    REQUIRE(entries_of(root.children) == std::vector<std::size_t>{1, 2, 3});
    const auto& fork = root.children[1];
    CHECK(fork.role == PromptRole::Fork);
    CHECK(entries_of(fork.children) == std::vector<std::size_t>{4});
    CHECK(fork.prompt_count == 2);
    CHECK(root.prompt_count == 5);
    CHECK(root.latest == 4);
}

TEST_CASE("PromptTree lists a fork whose parent is not listed at the top", "[history][tree]") {
    const std::vector<PromptHistoryEntry> records = {
        sent("orphan fork", "f", "/w", "gone"),
    };
    const auto forest = build_prompt_tree(records, {});
    REQUIRE(forest.roots.size() == 1);
    CHECK(forest.roots[0].role == PromptRole::Initial);
}

TEST_CASE("PromptTree lists threads whose parents form a cycle once each", "[history][tree]") {
    const std::vector<PromptHistoryEntry> records = {
        sent("x", "x", "/w", "y"),
        sent("y", "y", "/w", "x"),
    };
    const auto forest = build_prompt_tree(records, {});
    CHECK(forest.prompt_count == 2);
}

TEST_CASE("PromptTree leaves drafts and commands out unless asked", "[history][tree]") {
    const std::vector<PromptHistoryEntry> records = {
        sent("/model", "a"),
        draft("half a thought", "a"),
        sent("real prompt", "a"),
        sent("/clear", "a"),
    };

    const auto hidden = build_prompt_tree(records, {});
    REQUIRE(hidden.roots.size() == 1);
    // The thread starts at its first listed prompt.
    CHECK(hidden.roots[0].entry == 2);
    CHECK(hidden.roots[0].children.empty());

    const auto shown = build_prompt_tree(records, {.include_drafts = true, .include_commands = true});
    REQUIRE(shown.roots.size() == 1);
    CHECK(shown.roots[0].entry == 0);
    CHECK(shown.roots[0].prompt_count == 4);

    CHECK(build_prompt_tree(std::vector{sent("/help", "a")}, {}).roots.empty());
}

TEST_CASE("PromptTree lists the current thread, then this workspace, then the rest",
          "[history][tree]") {
    const std::vector<PromptHistoryEntry> records = {
        sent("current", "cur", "/elsewhere"),
        sent("local old", "l1", "/here"),
        sent("other", "o", "/elsewhere"),
        sent("local new", "l2", "/here"),
        sent("legacy", ""),
    };
    const auto forest = build_prompt_tree(records, {
        .current_session = "cur",
        .current_workspace = "/here",
    });

    // The current thread counts as local even from another workspace.
    CHECK(entries_of(forest.roots) == std::vector<std::size_t>{0, 3, 1, 4, 2});
    CHECK(forest.local_count == 3);
}

TEST_CASE("PromptTree keeps entries without a session apart", "[history][tree]") {
    const std::vector<PromptHistoryEntry> records = {
        PromptHistoryEntry{.text = "one"},
        PromptHistoryEntry{.text = "two"},
    };
    const auto forest = build_prompt_tree(records, {});
    CHECK(entries_of(forest.roots) == std::vector<std::size_t>{1, 0});
    CHECK(forest.local_count == 2);  // No workspace to compare with.
}
