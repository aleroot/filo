#include <catch2/catch_test_macros.hpp>

#include "core/agent/UnfinishedReply.hpp"

using core::agent::announces_next_action;

TEST_CASE("A reply that announces its next action and ends is unfinished", "[unexpected-stop]") {
    CHECK(announces_next_action("The parser drops the last token. Let me check the tokenizer."));
    CHECK(announces_next_action("Let me read the file:"));
    CHECK(announces_next_action("Found it.\n\nNow, let me run the tests."));
    CHECK(announces_next_action("I'll now update the config to match."));
    CHECK(announces_next_action("I\xE2\x80\x99ll fix the import next."));  // typographic apostrophe
    CHECK(announces_next_action("OK. I'm going to search for the other callers."));
    CHECK(announces_next_action("Now checking the logs."));
    CHECK(announces_next_action("Here are the results:"));
    CHECK(announces_next_action("Next, let's verify the build."));
    CHECK(announces_next_action("The build is clean and all 5 tests pass. Next, I'll check whether the new strings reached the catalog."));
}

TEST_CASE("A finished reply, a question or an offer is not unfinished", "[unexpected-stop]") {
    CHECK_FALSE(announces_next_action(""));
    CHECK_FALSE(announces_next_action("The build passes and all 84 tests are green."));
    CHECK_FALSE(announces_next_action("Let me know if you want the other variant too."));
    CHECK_FALSE(announces_next_action("Should I also update the docs?"));
    CHECK_FALSE(announces_next_action("I'll leave the old path in place, as it is still used."));
    CHECK_FALSE(announces_next_action("I can run the integration suite if you want."));
    CHECK_FALSE(announces_next_action("I'll update the docs in a follow-up."));
    CHECK_FALSE(announces_next_action("Run it with:\n\n```sh\nmake test\n```"));
    CHECK_FALSE(announces_next_action("Here is the start:\n```cpp\nint main() {"));  // cut mid-block
    CHECK_FALSE(announces_next_action("Done:"));
    // Seen in real sessions: work that waits for the user or comes later.
    CHECK_FALSE(announces_next_action(
        "Close the window when you're done. I'll delete `WakeDemo.swift` before anything is committed."));
    CHECK_FALSE(announces_next_action("There's a scratch worktree at `/tmp/x`. I'll remove it once we're done."));
    CHECK_FALSE(announces_next_action(
        "If the warning comes back, tell me what it highlights.\n\nThen I'll fix the actual cause."));
    CHECK_FALSE(announces_next_action("Please enable MusicKit first. Then I'll build the service."));
    CHECK_FALSE(announces_next_action("Should I run the measurement now? I'll check first that the machine is idle."));
    CHECK_FALSE(announces_next_action("## AI usage\n\n- [ ] I have read this description.\n- AI usage disclosure:"));
    CHECK_FALSE(announces_next_action("The mention could read:\n\n> this is useful per request or per session:"));
    CHECK_FALSE(announces_next_action("Recap: fixed the parser (see [Parser.cpp](/src/Parser.cpp:42))"));
}
