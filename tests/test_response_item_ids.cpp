#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/llm/protocols/ResponseItemIds.hpp"

#include <regex>
#include <string>
#include <vector>

using core::llm::protocols::assign_missing_item_ids;
using core::llm::protocols::response_item_id_prefix;
using core::llm::protocols::without_assigned_id;

namespace {

[[nodiscard]] std::string id_of(const std::string& item) {
    static const std::regex id(R"re("id":"([^"]+)")re");
    std::smatch match;
    return std::regex_search(item, match, id) ? match[1].str() : std::string{};
}

} // namespace

TEST_CASE("Response items get ids by type, as Codex names them", "[openai][responses][item-ids]") {
    CHECK(response_item_id_prefix("message") == "msg");
    CHECK(response_item_id_prefix("function_call_output") == "fco");
    CHECK(response_item_id_prefix("custom_tool_call") == "ctc");
    CHECK(response_item_id_prefix("additional_tools") == "at");
    CHECK(response_item_id_prefix("configuration_update").empty());
    CHECK(response_item_id_prefix("compaction_trigger").empty());
}

TEST_CASE("Item ids are stable per conversation and distinct per item", "[openai][responses][item-ids]") {
    const std::vector<std::string> sent{
        R"({"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]})",
        R"({"type":"message","role":"user","content":[{"type":"input_text","text":"hi"}]})",
        R"({"id":"msg_server","type":"message","role":"assistant","content":[]})",
        R"({"type":"function_call_output","call_id":"call_1","output":"ok"})",
        R"({"type":"configuration_update","reasoning":{"effort":"high"}})",
    };
    auto first = sent;
    assign_missing_item_ids(first, "thread-a");

    // Every item that may carry an id has one; the endpoint's own stays.
    CHECK(id_of(first[0]).starts_with("msg_"));
    CHECK(id_of(first[3]).starts_with("fco_"));
    CHECK(id_of(first[2]) == "msg_server");
    CHECK(first[4] == sent[4]);
    // Two identical messages are two items.
    CHECK(id_of(first[0]) != id_of(first[1]));
    CHECK(std::regex_match(id_of(first[0]),
                           std::regex("msg_[0-9a-f]{8}-[0-9a-f]{4}-8[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")));

    // The next request of the conversation sends the same ids, so it extends
    // the previous one exactly; another conversation sends others.
    auto again = sent;
    assign_missing_item_ids(again, "thread-a");
    CHECK(again == first);
    auto other = sent;
    assign_missing_item_ids(other, "thread-b");
    CHECK(id_of(other[0]) != id_of(first[0]));
}

TEST_CASE("A generated id is removed again for comparison; the endpoint's ids stay",
          "[openai][responses][item-ids]") {
    const std::vector<std::string> sent{
        R"({"type":"message","role":"user","content":[]})",
        R"({"type":"function_call_output","call_id":"c","output":"x"})",
    };
    auto with_ids = sent;
    assign_missing_item_ids(with_ids, "thread");
    for (std::size_t i = 0; i < sent.size(); ++i) {
        CHECK(with_ids[i] != sent[i]);
        CHECK(without_assigned_id(with_ids[i]) == sent[i]);
    }
    const std::string server = R"({"id":"msg_server","type":"message","role":"assistant","content":[]})";
    CHECK(without_assigned_id(server) == server);
    // A single-member object has no comma after the id.
    CHECK(without_assigned_id(R"({"id":"msg_0fd46392-41aa-81bd-bf88-c24cf64d29a6"})") == "{}");
}
