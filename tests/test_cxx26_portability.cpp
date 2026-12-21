#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

// Offsets of ranges algorithm calls whose second argument is a string
// literal, e.g. find(strings, "id").
std::vector<std::size_t> literal_needle_calls(std::string_view text) {
    constexpr std::array<std::string_view, 5> kAlgorithms{"find(", "contains(", "count(", "remove(", "replace("};
    constexpr std::string_view kNamespace = "std::ranges::";
    std::vector<std::size_t> found;
    for (std::size_t at = text.find(kNamespace); at != std::string_view::npos;
         at = text.find(kNamespace, at + 1)) {
        const auto rest = text.substr(at + kNamespace.size());
        std::size_t i = 0;
        for (const auto name : kAlgorithms) {
            if (rest.starts_with(name)) i = name.size();
        }
        if (i == 0) continue;
        // Skip the first argument up to its top-level comma.
        int depth = 0;
        for (; i < rest.size(); ++i) {
            const char c = rest[i];
            if (c == '(' || c == '{' || c == '[') ++depth;
            else if (c == ')' || c == '}' || c == ']') {
                if (depth-- == 0) break;
            } else if (c == ',' && depth == 0) break;
            else if (c == '"' || c == ';') break;
        }
        if (i >= rest.size() || rest[i] != ',') continue;
        ++i;
        while (i < rest.size() && std::isspace(static_cast<unsigned char>(rest[i]))) ++i;
        if (i < rest.size() && rest[i] == '"') found.push_back(at);
    }
    return found;
}

std::size_t line_of(std::string_view text, std::size_t offset) {
    std::size_t line = 1;
    for (std::size_t i = 0; i < offset; ++i) line += text[i] == '\n';
    return line;
}

} // namespace

TEST_CASE("The literal-needle scanner flags only string-literal needles", "[cxx26]") {
    CHECK(literal_needle_calls(R"(std::ranges::find(v, "x"))").size() == 1);
    CHECK(literal_needle_calls("std::ranges::find(m.aliases,\n    \"x\")").size() == 1);
    CHECK(literal_needle_calls(R"(std::ranges::count(f(a, b), "x"))").size() == 1);
    CHECK(literal_needle_calls(R"(std::ranges::find(v, std::string_view{"x"}))").empty());
    CHECK(literal_needle_calls(R"(std::ranges::find(v, id, &M::id))").empty());
    CHECK(literal_needle_calls(R"(std::ranges::find_if(v, "x"))").empty());
}

// C++26 (P2865R6) removed comparisons between arrays. A string literal needle
// types as char[N], so std::ranges::find(strings, "id") needs
// equality_comparable<char[N]> and no longer compiles with GCC 16, which CI
// uses. AppleClang still accepts it, so only this scan catches it locally.
// Pass a std::string_view or std::string needle instead.
TEST_CASE("No ranges algorithm compares against a string literal needle", "[cxx26]") {
    const std::filesystem::path root = FILO_SOURCE_DIR;
    std::vector<std::string> offending;
    for (const auto* dir : {"src", "tests"}) {
        for (const auto& entry : std::filesystem::recursive_directory_iterator(root / dir)) {
            const auto ext = entry.path().extension();
            if (!entry.is_regular_file() || (ext != ".cpp" && ext != ".hpp" && ext != ".h")) continue;
            if (entry.path().filename() == "test_cxx26_portability.cpp") continue;
            std::ifstream in(entry.path(), std::ios::binary);
            std::stringstream buffer;
            buffer << in.rdbuf();
            const std::string text = buffer.str();
            for (const auto at : literal_needle_calls(text)) {
                offending.push_back(entry.path().lexically_relative(root).generic_string() + ":" +
                                    std::to_string(line_of(text, at)));
            }
        }
    }
    for (const auto& where : offending) UNSCOPED_INFO("literal needle: " << where);
    CHECK(offending.empty());
}
