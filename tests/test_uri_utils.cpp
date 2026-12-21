#include <catch2/catch_test_macros.hpp>

#include "core/utils/UriUtils.hpp"

#include <string>

TEST_CASE("uri::percent_decode decodes valid percent-encoded bytes", "[utils][uri]") {
    std::string decoded;
    REQUIRE(core::utils::uri::percent_decode("file%3A%2F%2Ftmp%2Fhello%20world", decoded));
    REQUIRE(decoded == "file://tmp/hello world");
}

TEST_CASE("uri::percent_decode rejects malformed encodings", "[utils][uri]") {
    std::string decoded;
    REQUIRE_FALSE(core::utils::uri::percent_decode("%", decoded));
    REQUIRE_FALSE(core::utils::uri::percent_decode("%A", decoded));
    REQUIRE_FALSE(core::utils::uri::percent_decode("%ZZ", decoded));
}

TEST_CASE("uri::form_decode decodes plus and percent and keeps malformed escapes",
          "[utils][uri]") {
    using core::utils::uri::form_decode;
    CHECK(form_decode("a+b%2Bc%3d%41") == "a b+c=A");
    CHECK(form_decode("100%") == "100%");
    CHECK(form_decode("%4") == "%4");
    CHECK(form_decode("%ZZ%+1") == "%ZZ% 1");
}

TEST_CASE("uri::percent_encode_uri_path escapes reserved bytes and keeps path chars",
          "[utils][uri]") {
    const auto encoded =
        core::utils::uri::percent_encode_uri_path("/tmp/hello world?#.txt");
    REQUIRE(encoded == "/tmp/hello%20world%3F%23.txt");
}

TEST_CASE("uri percent encode/decode round-trip for path text", "[utils][uri]") {
    constexpr std::string_view raw = "/root/space dir/a+b@c";
    const std::string encoded = core::utils::uri::percent_encode_uri_path(raw);

    std::string decoded;
    REQUIRE(core::utils::uri::percent_decode(encoded, decoded));
    REQUIRE(decoded == raw);
}

TEST_CASE("uri::percent_encode_uri_query_component escapes query delimiters",
          "[utils][uri]") {
    const auto encoded =
        core::utils::uri::percent_encode_uri_query_component("page token&after=model/1");
    REQUIRE(encoded == "page%20token%26after%3Dmodel%2F1");
}

TEST_CASE("uri::extract_http_host parses authority safely", "[utils][uri]") {
    REQUIRE(core::utils::uri::extract_http_host("https://localhost:11434/v1").value() == "localhost");
    REQUIRE(core::utils::uri::extract_http_host("http://[::1]:8080").value() == "::1");
    REQUIRE(core::utils::uri::extract_http_host("https://localhost.run/v1").value() == "localhost.run");
    REQUIRE_FALSE(core::utils::uri::extract_http_host("file:///tmp/test").has_value());
    REQUIRE_FALSE(core::utils::uri::extract_http_host("http://user@localhost:11434").has_value());
}

TEST_CASE("uri::is_loopback_http_url requires exact loopback host", "[utils][uri]") {
    REQUIRE(core::utils::uri::is_loopback_http_url("http://localhost:11434"));
    REQUIRE(core::utils::uri::is_loopback_http_url("http://127.0.0.1:11434"));
    REQUIRE(core::utils::uri::is_loopback_http_url("http://[::1]:11434"));

    REQUIRE_FALSE(core::utils::uri::is_loopback_http_url("https://localhost.run/v1"));
    REQUIRE_FALSE(core::utils::uri::is_loopback_http_url("https://127.0.0.1.example.com/v1"));
}

TEST_CASE("append_query_params picks the separator and percent-encodes",
          "[uri][query]") {
    using core::utils::uri::append_query_params;
    CHECK(append_query_params("https://h/p", {}) == "https://h/p");
    CHECK(append_query_params("https://h/p", {{"key", "a b&c"}})
          == "https://h/p?key=a%20b%26c");
    CHECK(append_query_params("https://h/p?alt=sse", {{"key", "k"}})
          == "https://h/p?alt=sse&key=k");
}

TEST_CASE("encode_unsafe_url_bytes encodes what a URL cannot carry and nothing else",
          "[utils][uri]") {
    using core::utils::uri::encode_unsafe_url_bytes;
    // The URL a model sent to fetch_url (2026-12-19), refused by curl.
    CHECK(encode_unsafe_url_bytes(
              "https://docs.liquid.ai/.well-known/search?q=writing effective questions")
          == "https://docs.liquid.ai/.well-known/search?q=writing%20effective%20questions");
    // Valid URLs, reserved characters and existing escapes come back unchanged.
    for (const auto url : {"https://h/p?a=b&c=d#frag", "https://h/a%20b?x=%2F&y=1+2",
                           "https://h:8080/p;x=1/@:!$'()*,=", "https://h", "https://h/"}) {
        INFO(url);
        CHECK(encode_unsafe_url_bytes(url) == url);
    }
    CHECK(encode_unsafe_url_bytes("https://h/p?q=a|b{c}\"<x>") == "https://h/p?q=a%7Cb%7Bc%7D%22%3Cx%3E");
    CHECK(encode_unsafe_url_bytes("https://h/100%?q=%zz%4") == "https://h/100%25?q=%25zz%254");
    CHECK(encode_unsafe_url_bytes("https://h/caf\xc3\xa9\t") == "https://h/caf%C3%A9%09");
}
