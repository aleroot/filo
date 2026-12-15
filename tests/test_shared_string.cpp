#include <catch2/catch_test_macros.hpp>

#include "core/llm/Models.hpp"
#include "core/utils/SharedString.hpp"

#include <format>
#include <string>
#include <vector>

using core::utils::SharedString;

TEST_CASE("A shared string's copies share one buffer until one is reassigned",
          "[utils][shared-string]") {
    SharedString original = std::string(1 << 20, 'a');
    const SharedString copy = original;
    CHECK(copy.data() == original.data());
    CHECK(copy == original);

    original = "replaced";
    CHECK(original == "replaced");
    CHECK(copy.size() == std::size_t{1} << 20);
    CHECK(copy.str() == std::string(1 << 20, 'a'));

    original.clear();
    CHECK(original.empty());
    CHECK(original == "");
    CHECK(original.str().empty());
}

TEST_CASE("A shared string reads like the std::string it replaces", "[utils][shared-string]") {
    const SharedString url = "data:image/png;base64,QUJD";
    CHECK(url.starts_with("data:"));
    CHECK(url.ends_with('D'));
    CHECK_FALSE(url.ends_with("x"));
    CHECK(url.find(',') == 21);
    CHECK(url.substr(0, 4) == "data");
    CHECK(std::format("<{}>", url) == "<data:image/png;base64,QUJD>");
    CHECK(url + "!" == "data:image/png;base64,QUJD!");
    const std::string& as_string = url;
    CHECK(as_string == "data:image/png;base64,QUJD");
    CHECK(SharedString{} == SharedString{std::string{}});
}

TEST_CASE("Copying a conversation does not copy the bytes of its inline images",
          "[utils][shared-string][media]") {
    const std::string data_url = "data:image/png;base64," + std::string(3 << 20, 'A');
    std::vector<core::llm::Message> history{core::llm::Message{
        .role = "tool",
        .content_parts = {core::llm::ContentPart::make_image_url(data_url)},
    }};

    // What a request snapshot does with the history.
    const auto request = history;
    CHECK(request.front().content_parts.front().url.data()
          == history.front().content_parts.front().url.data());

    // The history moving on leaves the snapshot as it was.
    history.front().content_parts.front().url = "data:image/png;base64,QkJC";
    CHECK(request.front().content_parts.front().url == data_url);
}
