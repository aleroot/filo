#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/persistence/BundleFile.hpp"
#include "core/utils/Gzip.hpp"
#include "core/utils/InterprocessFile.hpp"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <format>
#include <fstream>
#include <random>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;
using core::persistence::BundleFile;
using Catch::Matchers::ContainsSubstring;

namespace {

struct TempDir {
    fs::path path;
    TempDir() {
        static std::atomic<unsigned> counter{0};
        path = fs::temp_directory_path()
            / std::format("filo_bundle_{}_{}_{}", ::getpid(), std::random_device{}(), counter.fetch_add(1));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

constexpr BundleFile::Format kTest{.kind = "test", .note = "Read it with the test."};
constexpr std::size_t kMax = 1 << 20;

BundleFile::Contents read_back(const fs::path& path) {
    auto contents = BundleFile::read(path, "test", kMax);
    REQUIRE(contents);
    REQUIRE(*contents);
    return std::move(**contents);
}

std::string bytes_of(const fs::path& path) { return core::utils::read_file(path).value_or(""); }

void write_bytes(const fs::path& path, std::string_view bytes) {
    std::ofstream(path, std::ios::binary | std::ios::trunc) << bytes;
}

} // namespace

TEST_CASE("A bundle reads back as its snapshot and records, in order", "[persistence][bundle]") {
    TempDir dir;
    const auto path = dir.path / "state.filo";
    CHECK_FALSE(BundleFile::read(path, "test", kMax).value());  // Nothing saved yet.

    BundleFile file(path, kTest);
    CHECK_FALSE(file.amend("before any snapshot"));
    REQUIRE(file.replace("snapshot"));
    REQUIRE(file.amend("first"));
    REQUIRE(file.amend("", BundleFile::Durability::Deferred));  // Empty records are records.
    REQUIRE(file.amend("third"));
    REQUIRE(file.sync());

    const auto contents = read_back(path);
    CHECK(contents.snapshot == "snapshot");
    CHECK(contents.records == std::vector<std::string>{"first", "", "third"});
    CHECK(contents.position.end == fs::file_size(path));
    CHECK(file.position()->end == contents.position.end);

    // One file: nothing else is written beside it.
    CHECK(std::distance(fs::directory_iterator(dir.path), fs::directory_iterator{}) == 1);

    // Replacing drops the records.
    REQUIRE(file.replace("second snapshot"));
    const auto replaced = read_back(path);
    CHECK(replaced.snapshot == "second snapshot");
    CHECK(replaced.records.empty());
}

TEST_CASE("A bundle says what it is and is not mistaken for JSON or gzip", "[persistence][bundle]") {
    TempDir dir;
    const auto path = dir.path / "state.filo";
    BundleFile file(path, {.kind = "test", .note = "line one\nline two"});
    REQUIRE(file.replace(R"({"json":true})"));
    REQUIRE(file.amend(R"({"more":1})"));

    const auto bytes = bytes_of(path);
    CHECK(bytes.starts_with("FILO BUNDLE 1\nkind: test\nencoding: gzip\nnote: line one line two\n\n"));
    CHECK(BundleFile::is_bundle(bytes));
    CHECK_FALSE(BundleFile::is_bundle(R"({"json":true})"));
    // Decompressing it by hand fails loudly instead of showing a stale snapshot.
    CHECK_FALSE(core::utils::gzip::is_compressed(bytes));
    CHECK_FALSE(core::utils::gzip::decompress(bytes));
    CHECK(bytes.find(R"({"json":true})") == std::string::npos);  // Payloads are compressed.
}

TEST_CASE("A bundle is refused when this build cannot read it faithfully", "[persistence][bundle]") {
    TempDir dir;
    const auto path = dir.path / "state.filo";
    BundleFile file(path, kTest);
    REQUIRE(file.replace("snapshot"));
    const auto bytes = bytes_of(path);
    const auto body = bytes.substr(bytes.find("\n\n") + 2);
    const auto with_header = [&](std::string_view header) {
        write_bytes(path, std::string(header) + body);
        return BundleFile::read(path, "test", kMax);
    };

    SECTION("another kind") {
        const auto read = BundleFile::read(path, "session", kMax);
        REQUIRE_FALSE(read);
        CHECK_THAT(read.error(), ContainsSubstring("holds 'test', not 'session'"));
    }
    SECTION("a later version") {
        const auto read = with_header("FILO BUNDLE 2\nkind: test\nencoding: gzip\n\n");
        REQUIRE_FALSE(read);
        CHECK_THAT(read.error(), ContainsSubstring("needs a newer Filo"));
    }
    SECTION("a transform it does not know, such as encryption") {
        for (const auto* encoding : {"aes-256-gcm", "gzip, aes-256-gcm", "zstd"}) {
            const auto read = with_header(std::format("FILO BUNDLE 1\nkind: test\nencoding: {}\n\n", encoding));
            REQUIRE_FALSE(read);
            CHECK_THAT(read.error(), ContainsSubstring("needs a newer Filo"));
        }
    }
    SECTION("no encoding") {
        CHECK_FALSE(with_header("FILO BUNDLE 1\nkind: test\n\n"));
    }
    SECTION("fields it does not know are informational") {
        const auto read = with_header("FILO BUNDLE 1\nkind: test\nwritten-by: filo 9\nencoding: gzip\n\n");
        REQUIRE(read);
        REQUIRE(*read);
        CHECK((*read)->snapshot == "snapshot");
    }
    SECTION("not a bundle") {
        write_bytes(path, R"({"plain":"json"})");
        const auto read = BundleFile::read(path, "test", kMax);
        REQUIRE_FALSE(read);
        CHECK_THAT(read.error(), ContainsSubstring("not a Filo bundle"));
    }
    SECTION("larger than allowed") {
        CHECK_FALSE(BundleFile::read(path, "test", 16));
    }
    SECTION("small records that decode to more than allowed all together") {
        BundleFile writer(path, kTest);
        REQUIRE(writer.replace(std::string(1000, 's')));
        for (int i = 0; i < 4; ++i) REQUIRE(writer.amend(std::string(1000, 'r')));
        CHECK(BundleFile::read(path, "test", 6000));  // 5000 bytes decoded.
        const auto read = BundleFile::read(path, "test", 4500);  // Each frame fits; together they do not.
        REQUIRE_FALSE(read);
        CHECK_THAT(read.error(), ContainsSubstring("does not decode within 4500 bytes"));
    }
    SECTION("one record that alone decodes to more than allowed") {
        BundleFile writer(path, kTest);
        REQUIRE(writer.replace("small"));
        REQUIRE(writer.amend(std::string(10'000, 'r')));
        REQUIRE(writer.amend("after it"));
        CHECK_FALSE(BundleFile::read(path, "test", 5000));  // Refused, not cut short.
    }
    SECTION("not a regular file") {
        fs::remove(path);
        fs::create_symlink(dir.path / "elsewhere", path);
        CHECK_FALSE(BundleFile::read(path, "test", kMax));
    }
}

TEST_CASE("A bundle cut anywhere reads as the records written before the cut", "[persistence][bundle]") {
    TempDir dir;
    const auto path = dir.path / "state.filo";
    const std::vector<std::string> records{"one", std::string(300, 'x'), "three"};
    BundleFile file(path, kTest);
    REQUIRE(file.replace("snapshot"));
    std::vector<std::uint64_t> ends{*file.position()->end};
    for (const auto& record : records) {
        REQUIRE(file.amend(record));
        ends.push_back(*file.position()->end);
    }
    const auto whole = bytes_of(path);
    REQUIRE(ends.back() == whole.size());

    for (std::size_t cut = 0; cut < whole.size(); ++cut) {
        INFO("cut at " << cut);
        write_bytes(path, std::string_view(whole).substr(0, cut));
        const auto read = BundleFile::read(path, "test", kMax);
        if (cut < ends.front()) {
            CHECK_FALSE(read);  // The header or snapshot itself is damaged.
            continue;
        }
        REQUIRE(read);
        REQUIRE(*read);
        const auto complete = static_cast<std::size_t>(
            std::ranges::upper_bound(ends, cut) - ends.begin() - 1);
        CHECK((*read)->snapshot == "snapshot");
        CHECK((*read)->records == std::vector<std::string>(records.begin(), records.begin() + complete));
        // Only a file ending exactly after a record may be extended.
        const bool clean = std::ranges::find(ends, cut) != ends.end();
        CHECK((*read)->position.end.has_value() == clean);
        BundleFile writer(path, kTest);
        writer.adopt((*read)->position);
        CHECK(writer.amend("next") == clean);
    }
}

TEST_CASE("A damaged record ends the records a bundle yields", "[persistence][bundle]") {
    TempDir dir;
    const auto path = dir.path / "state.filo";
    BundleFile file(path, kTest);
    REQUIRE(file.replace("snapshot"));
    REQUIRE(file.amend("first"));
    const auto second_start = *file.position()->end;
    REQUIRE(file.amend("second"));
    REQUIRE(file.amend("third"));

    auto bytes = bytes_of(path);
    bytes[second_start + 10] ^= 0x40;
    write_bytes(path, bytes);
    const auto contents = read_back(path);
    CHECK(contents.records == std::vector<std::string>{"first"});
    CHECK_FALSE(contents.position.end);
}

TEST_CASE("A bundle is only extended as its writer left it", "[persistence][bundle]") {
    TempDir dir;
    const auto path = dir.path / "state.filo";
    BundleFile first(path, kTest);
    REQUIRE(first.replace("snapshot"));

    SECTION("replaced by another writer") {
        BundleFile second(path, kTest);
        REQUIRE(second.replace("other"));
        CHECK_FALSE(first.amend("stale"));
        CHECK(read_back(path).snapshot == "other");
        CHECK(read_back(path).records.empty());
    }
    SECTION("extended by another writer") {
        BundleFile second(path, kTest);
        second.adopt(read_back(path).position);
        REQUIRE(second.amend("theirs"));
        CHECK_FALSE(first.amend("mine"));
        CHECK(read_back(path).records == std::vector<std::string>{"theirs"});
    }
    SECTION("adopted from a read") {
        BundleFile second(path, kTest);
        second.adopt(read_back(path).position);
        REQUIRE(second.amend("adopted"));
        CHECK(read_back(path).records == std::vector<std::string>{"adopted"});
    }
    SECTION("stored in another encoding") {
        BundleFile plain(path, {.kind = "test", .note = "", .encoding = BundleFile::Encoding::Identity});
        plain.adopt(read_back(path).position);
        CHECK_FALSE(plain.amend("plain"));
        REQUIRE(plain.replace("plain snapshot"));
        REQUIRE(plain.amend("plain record"));
        const auto contents = read_back(path);
        CHECK(contents.snapshot == "plain snapshot");
        CHECK(contents.records == std::vector<std::string>{"plain record"});
        CHECK(contents.position.encoding == BundleFile::Encoding::Identity);
    }
}

TEST_CASE("A bundle refuses records once they outgrow its snapshot", "[persistence][bundle]") {
    TempDir dir;
    const auto path = dir.path / "state.filo";
    BundleFile file(path, {.kind = "test", .note = "", .encoding = BundleFile::Encoding::Identity}, 64);
    REQUIRE(file.replace(std::string(100, 's')));
    REQUIRE(file.amend(std::string(40, 'a')));  // 48 of 100 bytes.
    REQUIRE(file.amend(std::string(40, 'b')));  // 96.
    CHECK_FALSE(file.amend(std::string(40, 'c')));  // 144: replace instead.
    CHECK(read_back(path).records.size() == 2);
}
