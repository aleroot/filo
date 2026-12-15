#include <catch2/catch_test_macros.hpp>
#include "core/session/JournalMembers.hpp"
#include "core/utils/Gzip.hpp"

#include <algorithm>
#include <format>
#include <random>
#include <string>
#include <vector>

namespace members = core::session::journal_members;

namespace {
std::string member_of(std::string_view record) {
    auto member = members::encode(record);
    REQUIRE(member.has_value());
    return *member;
}
std::string random_bytes(std::size_t size, std::uint32_t seed) {
    std::mt19937 random(seed);
    std::string bytes(size, '\0');
    for (auto& byte : bytes) byte = static_cast<char>(random() & 0xff);
    return bytes;
}
} // namespace

TEST_CASE("A journal member gives back exactly the record it holds", "[journal][members]") {
    const std::vector<std::string> records{
        "",
        "\n",
        R"({"event":"clear","data":{}})" "\n",
        std::string(1, '\0'),
        std::string(3'000'000, 'x') + "\n",       // Compresses to almost nothing.
        random_bytes(700'000, 7),                  // Does not compress at all.
    };
    for (const auto& record : records) {
        const auto member = member_of(record);
        CHECK(members::probe(member).kind == members::Header::Complete);
        CHECK(members::probe(member).length == member.size());
        CHECK(members::decode(member) == record);
        // Any gzip reader reads it.
        CHECK(core::utils::gzip::decompress(member).value() == record);
    }
}

TEST_CASE("Journal members concatenate into one gzip stream", "[journal][members]") {
    std::string file;
    std::string text;
    for (int i = 0; i < 50; ++i) {
        const auto record = std::format(R"({{"n":{},"pad":"{}"}})", i, std::string(i * 37, 'p')) + "\n";
        text += record;
        file += member_of(record);
    }
    CHECK(core::utils::gzip::decompress(file).value() == text);
    std::size_t skipped = 1;
    const auto records = members::decode_all(file, &skipped);
    REQUIRE(records.size() == 50);
    CHECK(skipped == 0);
    std::string joined;
    for (const auto& record : records) joined += record;
    CHECK(joined == text);
}

TEST_CASE("Header probing tells a member, a torn member and foreign bytes apart", "[journal][members]") {
    const auto member = member_of("record\n");
    for (std::size_t cut = 1; cut < members::kHeaderBytes; ++cut)
        CHECK(members::probe(member.substr(0, cut)).kind == members::Header::Partial);
    CHECK(members::probe(member.substr(0, members::kHeaderBytes)).kind == members::Header::Complete);
    CHECK(members::probe("{\"plain\":\"json\"}\n").kind == members::Header::Foreign);
    CHECK(members::probe(std::string(32, '\0')).kind == members::Header::Foreign);
    // A plain gzip member (no length field) is not one of ours.
    CHECK(members::probe(core::utils::gzip::compress("record\n")).kind == members::Header::Foreign);
    auto tiny = member;
    tiny[16] = 5;  // A length shorter than any member.
    tiny[17] = tiny[18] = tiny[19] = 0;
    CHECK(members::probe(tiny).kind == members::Header::Foreign);
}

TEST_CASE("A damaged member never decodes", "[journal][members]") {
    const auto record = std::string(R"({"event":"tool_result","data":{"content":")") + std::string(5000, 'a') + "\"}}\n";
    const auto member = member_of(record);
    // Every single-byte change is caught, and so is every truncation. Not
    // checked: MTIME, XFL and OS, which no reader uses, and the last deflate
    // byte, whose padding bits inflate ignores (the record is unchanged).
    for (std::size_t at = 0; at < member.size(); ++at) {
        if ((at >= 4 && at <= 9) || at == member.size() - members::kTrailerBytes - 1) continue;
        auto damaged = member;
        damaged[at] = static_cast<char>(damaged[at] ^ 0x41);
        CHECK_FALSE(members::decode(damaged).has_value());
    }
    for (std::size_t cut = 0; cut < member.size(); ++cut)
        CHECK_FALSE(members::decode(member.substr(0, cut)).has_value());
    CHECK_FALSE(members::decode(member + "x").has_value());
}

TEST_CASE("Reading steps over damage and keeps every intact record", "[journal][members]") {
    const auto first = member_of("first\n");
    const auto second = member_of("second\n");
    const auto third = member_of("third\n");
    auto damaged = second;
    damaged[members::kHeaderBytes + 1] = static_cast<char>(damaged[members::kHeaderBytes + 1] ^ 0x10);

    std::size_t skipped = 0;
    auto records = members::decode_all(first + damaged + third, &skipped);
    CHECK(records == std::vector<std::string>{"first\n", "third\n"});
    CHECK(skipped == damaged.size());

    records = members::decode_all(first + "garbage between records" + third, &skipped);
    CHECK(records == std::vector<std::string>{"first\n", "third\n"});
    CHECK(skipped == std::string_view("garbage between records").size());

    records = members::decode_all(first + third.substr(0, third.size() - 3), &skipped);
    CHECK(records == std::vector<std::string>{"first\n"});
    CHECK(skipped == third.size() - 3);

    CHECK(members::find_intact(first + third, 1) == first.size());
    CHECK(members::find_intact(first, 1) == std::string_view::npos);
}

TEST_CASE("Random damage never crashes a reader or invents a record", "[journal][members]") {
    std::string file;
    std::vector<std::string> written;
    for (int i = 0; i < 40; ++i) {
        written.push_back(std::format("{{\"n\":{}}}\n", i) + random_bytes(static_cast<std::size_t>(i) * 13, i));
        file += member_of(written.back());
    }
    std::mt19937 random(2026);
    for (int round = 0; round < 300; ++round) {
        auto damaged = file;
        const int hits = 1 + static_cast<int>(random() % 8);
        for (int hit = 0; hit < hits; ++hit)
            damaged[random() % damaged.size()] = static_cast<char>(random() & 0xff);
        if (round % 3 == 0) damaged.resize(random() % damaged.size());
        for (const auto& record : members::decode_all(damaged))
            CHECK(std::ranges::find(written, record) != written.end());
    }
}

TEST_CASE("A member claiming a huge record is refused without reading that much", "[journal][members]") {
    auto member = member_of("short\n");
    // Claim the largest size a record may have.
    const auto claimed = static_cast<std::uint32_t>(members::kMaxRecordBytes);
    for (std::size_t i = 0; i < 4; ++i)
        member[member.size() - 4 + i] = static_cast<char>((claimed >> (8 * i)) & 0xff);
    CHECK_FALSE(members::decode(member).has_value());
    // And one over it is refused outright.
    for (std::size_t i = 0; i < 4; ++i)
        member[member.size() - 4 + i] = static_cast<char>(((claimed + 1) >> (8 * i)) & 0xff);
    CHECK_FALSE(members::decode(member).has_value());
}

TEST_CASE("Journal recovery works at every split of a damaged stream", "[journal][members]") {
    const auto first = member_of("one");
    auto damaged = member_of("broken");
    const auto last = member_of("two");
    // Its claimed length overlaps the next member. Even a partial header
    // of that next member must be retained for the following chunk.
    damaged[16] = static_cast<char>(damaged.size() + 8);
    const auto bytes = first + damaged + last + first.substr(0, 7);
    for (std::size_t split = 0; split <= bytes.size(); ++split) {
        CAPTURE(split);
        std::string_view rest(bytes.data(), split);
        std::vector<std::string> records;
        std::size_t skipped = 0;
        const auto unread = bytes.size() - split;
        while (auto record = members::next_record(rest, unread, skipped)) records.push_back(*record);
        rest = std::string_view(bytes).substr(split - rest.size());
        while (auto record = members::next_record(rest, 0, skipped)) records.push_back(*record);
        CHECK(rest.empty());
        CHECK(skipped == damaged.size() + 7);
        CHECK(records == std::vector<std::string>{"one", "two"});
    }
}
