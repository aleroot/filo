#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "core/llm/MediaRejection.hpp"
#include "core/llm/Models.hpp"
#include "core/utils/Base64.hpp"

#include <algorithm>
#include <string>
#include <vector>

using namespace core::llm;
using Catch::Matchers::ContainsSubstring;

namespace {

/// A PNG header stating @p width x @p height, inline, under @p mime.
[[nodiscard]] ContentPart image(std::uint32_t width, std::uint32_t height, std::string mime, std::string name) {
    std::string bytes("\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR", 16);
    for (const auto value : {width, height}) {
        for (int shift = 24; shift >= 0; shift -= 8) bytes += static_cast<char>((value >> shift) & 0xFF);
    }
    bytes += std::string("\x08\x02\0\0\0", 5);
    auto part = ContentPart::make_image(std::move(name), mime);
    part.url = make_data_url(mime, core::utils::Base64::encode(bytes));
    return part;
}

[[nodiscard]] ChatRequest request_with(std::vector<ContentPart> parts) {
    ChatRequest request;
    request.model = "qwen4-max";
    Message user{.role = "user"};
    user.content_parts = std::move(parts);
    request.messages.push_back(std::move(user));
    return request;
}

/// Indexes of the selected parts of the first message, or nullopt.
[[nodiscard]] std::optional<std::vector<std::size_t>> pick(const ChatRequest& request, std::string_view error) {
    const auto parts = select_rejected_media_parts(request, error);
    if (!parts) return std::nullopt;
    std::vector<std::size_t> indexes;
    for (const auto& ref : *parts) indexes.push_back(ref.part);
    std::ranges::sort(indexes);
    return indexes;
}

using Picks = std::optional<std::vector<std::size_t>>;
const Picks kAll = std::nullopt;

} // namespace

TEST_CASE("Media rejection reasons are cleaned, redacted and bounded", "[media][rejection]") {
    CHECK(format_media_rejection_reason("400 image is 4618x3268;\n  the limit before resizing is 14745600 pixels")
          == "image is 4618x3268; the limit before resizing is 14745600 pixels");
    const auto proxy = format_media_rejection_reason("upstream http://bob:nested-secret@proxy.local:8080 failed");
    CHECK_THAT(proxy, !ContainsSubstring("nested-secret"));
    CHECK_THAT(proxy, ContainsSubstring("<redacted>@proxy.local:8080"));
    const auto bounded = format_media_rejection_reason("400 " + std::string(1000, 'x'));
    CHECK(bounded.size() <= 400);
    CHECK(bounded.ends_with("..."));

    const auto echoed = format_media_rejection_reason(
        "400 image is 4618x3268 (Authorization: Bearer sk-live-SECRETVALUE123456)");
    CHECK_THAT(echoed, !ContainsSubstring("SECRETVALUE123456"));
    CHECK_THAT(echoed, ContainsSubstring("Authorization: <redacted>"));
    CHECK_THAT(format_media_rejection_reason("400 rejected key sk-live-SECRETVALUE123456"),
               !ContainsSubstring("SECRETVALUE123456"));
    CHECK_THAT(format_media_rejection_reason(R"(400 bad image {"Authorization":"Bearer TEST_MARKER"})"),
               ContainsSubstring(R"({"Authorization":"<redacted>"})"));
    CHECK_THAT(format_media_rejection_reason(R"(400 bad image {"x-api-key":"TEST_MARKER"})"),
               ContainsSubstring(R"({"x-api-key":"<redacted>"})"));
    CHECK(format_media_rejection_reason("400 Bearer abcdefghijklmnop") == "Bearer <redacted>");
    CHECK(format_media_rejection_reason("400 use Bearer authentication for this endpoint")
          == "use Bearer authentication for this endpoint");
    const std::vector<std::string> secrets{"tok_TESTMARKER123456"};
    CHECK_THAT(format_media_rejection_reason("400 bad image; X-Proxy-Auth: tok_TESTMARKER123456", secrets),
               ContainsSubstring("X-Proxy-Auth: <redacted>"));
    const std::vector<std::string> short_secrets{"abc123", "long  secret"};
    CHECK(format_media_rejection_reason("400 X-Proxy-Auth: abc123; X-Token: long  secret", short_secrets)
          == "X-Proxy-Auth: <redacted>; X-Token: <redacted>");
    CHECK(format_media_rejection_reason("") == "HTTP 400");
    const auto signed_url = format_media_rejection_reason(
        "400 fetch https://oss.example/a.png?Expires=1&OSSAccessKeyId=x&Signature=SECRETSIG&x-amz-security-token=TOKEN1 failed");
    CHECK_THAT(signed_url, !ContainsSubstring("SECRETSIG"));
    CHECK_THAT(signed_url, !ContainsSubstring("TOKEN1"));
    CHECK_THAT(signed_url, ContainsSubstring("Expires=1"));
}

TEST_CASE("Only the oversized image is selected when a pixel limit is exceeded", "[media][rejection]") {
    const auto request = request_with({
        image(1512, 794, "image/jpeg", "IMG_1170.jpg"),
        image(1307, 924, "image/jpeg", "g1kphss6k.jpg"),
        image(4618, 3268, "image/gif", "HY3020e-1.gif"),
    });
    CHECK(pick(request, "400 image is 4618x3268; the limit before resizing is 14745600 pixels") == Picks{{2}});
    CHECK(pick(request, "400 image/jpeg image is 4618x3268; the limit before resizing is 14745600 pixels")
          == Picks{{2}});

    const auto two = request_with({image(800, 600, "image/jpeg", "small.jpg"), image(4000, 4000, "image/gif", "huge.gif")});
    CHECK(pick(two, "400 image exceeds limit of 14,745,600 pixels") == Picks{{1}});
}

TEST_CASE("A MIME type or file name in the message picks its part", "[media][rejection]") {
    const auto request = request_with({image(100, 100, "image/jpeg", "ok.jpg"), image(100, 100, "image/gif", "anim.gif")});
    CHECK(pick(request, "400 unsupported media type: image/gif") == Picks{{1}});
    CHECK(pick(request, "400 failed to decode anim.gif") == Picks{{1}});
}

TEST_CASE("Maximum dimensions are upper bounds", "[media][rejection]") {
    const auto request = request_with({image(2048, 2048, "image/jpeg", "at-limit.jpg"),
                                       image(3000, 2000, "image/gif", "over-limit.gif")});
    for (const auto* message : {"400 image dimensions exceed maximum 2048x2048", "400 image must be <= 2048x2048",
                                "400 image must be <=2048x2048"}) {
        CAPTURE(message);
        CHECK(pick(request, message) == Picks{{1}});
    }
}

TEST_CASE("A per-file error worded as a format rejection keeps valid images of that format",
          "[media][rejection]") {
    const auto request = request_with({image(100, 100, "image/png", "small.png"), image(3000, 100, "image/png", "wide.png")});
    for (const auto* message : {
             "400 invalid image/png; total pixels must not exceed 40000 pixels",
             "400 Invalid image/png (3000x100 exceeds 2048x2048)",
             "400 image/png dimensions 3000x100 exceed maximum width 2048 pixels",
             "400 Invalid image/png, exceeds maximum width 2048 pixels",
             "400 Invalid image/png; dimensions 3000x100 exceed maximum width 2048 pixels",
             "400 Invalid image/png\nDimensions 3000x100 exceed maximum width 2048 pixels",
             "400 image/png invalid, exceeds maximum width 2048 pixels",
             "400 Maximum width 2048 pixels. Image/png is invalid",
             "400 invalid image/png 3000x100",
             "400 invalid image/png, failed to decode wide.png",
         }) {
        CAPTURE(message);
        CHECK(pick(request, message) == Picks{{1}});
    }
    // A long diagnostic may hide a second rejection.
    std::string long_error = "invalid wide.png; ";
    for (int i = 0; i < 1500; ++i) long_error += "1x1,";
    CHECK(pick(request, long_error) == kAll);
    // Refusing the whole format condemns both.
    CHECK(pick(request, "400 Unsupported image/png, exceeds maximum width 2048 pixels") == kAll);
    CHECK(pick(request, "400 image/png is not supported; maximum width 2048 pixels") == kAll);
}

TEST_CASE("A stated limit does not cancel the format refusal beside it", "[media][rejection]") {
    const auto request = request_with({image(100, 100, "image/gif", "anim.gif"), image(100, 100, "image/jpeg", "photo.jpg"),
                                       image(100, 100, "image/png", "shot.png")});
    const std::vector<std::pair<const char*, std::size_t>> cases{
        {"400 unsupported image/gif, max 40000 pixels", 0},
        {"400 unsupported image/gif, max width 40000", 0},
        {"400 unsupported image/gif, maximum dimensions 2048x2048", 0},
        {"400 unsupported image/gif, max 2048x2048", 0},
        {"400 unsupported image/gif, minimum dimensions 64x64", 0},
        {"400 image/gif is not supported, use image/jpeg, max 40000 pixels", 0},
        {"400 invalid image/png, exceeds 40000 pixels", 2},
        {"400 invalid image/png, exceeds maximum width 2048 pixels", 2},
    };
    for (const auto& [message, expected] : cases) {
        CAPTURE(message);
        CHECK(pick(request, message) == Picks{{expected}});
    }
}

TEST_CASE("Pixel limits keep their axis and their kind", "[media][rejection]") {
    const auto oriented = request_with({image(1000, 3000, "image/jpeg", "portrait.jpg"),
                                        image(3000, 1000, "image/jpeg", "landscape.jpg")});
    CHECK(pick(oriented, "400 image exceeds maximum width 2048 pixels") == Picks{{1}});
    CHECK(pick(oriented, "400 image exceeds maximum height 2048 pixels") == Picks{{0}});
    CHECK(pick(oriented, "400 image is 3000x1000; maximum width 2048 pixels") == Picks{{1}});

    const auto sized = request_with({image(100, 100, "image/png", "small.png"), image(300, 300, "image/png", "large.png")});
    CHECK(pick(sized, "400 image exceeds maximum 40000 pixels") == Picks{{1}});
    CHECK(pick(sized, "400 image exceeds maximum width 40000 pixels") == kAll);
    CHECK(pick(sized, "400 image exceeds maximum total 40000 pixels") == Picks{{1}});
    CHECK(pick(sized, "400 image dimensions exceed maximum total 40000 pixels") == Picks{{1}});
    CHECK(pick(sized, "400 image exceeds maximum total width 40000 pixels") == kAll);

    const auto edges = request_with({image(64, 64, "image/png", "icon.png"), image(1512, 794, "image/jpeg", "screen.jpg"),
                                     image(9000, 500, "image/gif", "wide.gif")});
    CHECK(pick(edges, "400 image dimensions exceed max allowed size: 8000 pixels") == Picks{{2}});
    CHECK(pick(edges, "400 image exceeds maximum 8000 pixels") == Picks{{2}});
    CHECK(pick(edges, "400 wide.gif exceeds maximum 8000 pixels") == Picks{{2}});
}

TEST_CASE("Allow-listed types are told apart from the rejected one", "[media][rejection]") {
    const auto request = request_with({image(100, 100, "image/jpeg", "a.jpg"), image(100, 100, "image/png", "b.png"),
                                       image(100, 100, "image/gif", "c.gif")});
    for (const auto* message : {
             "400 Unsupported media type image/gif; convert to image/jpeg",
             "400 Unsupported image/gif. Supported: image/jpeg, image/png, image/webp",
             "400 Unsupported image/gif (supported: image/jpeg, image/png)",
             "400 Unsupported media type: image/gif (only image/jpeg is supported)",
             "400 image/gif is not supported: only image/jpeg is supported",
             "400 Unsupported image format; only image/jpeg and image/png are supported",
         }) {
        CAPTURE(message);
        CHECK(pick(request, message) == Picks{{2}});
    }
}

TEST_CASE("Reported sizes follow the file they are stated beside", "[media][rejection]") {
    const auto transposed = request_with({image(1512, 794, "image/jpeg", "ok.jpg"), image(4618, 3268, "image/gif", "big.gif")});
    CHECK(pick(transposed, "400 image is 3268x4618") == Picks{{1}});
    const auto twins = request_with({image(800, 600, "image/jpeg", "bad.jpg"), image(800, 600, "image/jpeg", "good.jpg")});
    CHECK(pick(twins, "400 failed to decode bad.jpg (800x600)") == Picks{{0}});
    // URLs in upstream errors never condemn a matching image.
    CHECK(pick(twins, "400 fetch https://cdn.example/thumbs/800x600/good.jpg failed") == kAll);
}

TEST_CASE("A header stating the largest dimensions still compares safely", "[media][rejection]") {
    const auto request = request_with({image(100, 100, "image/png", "small.png"),
                                       image(4294967295u, 4294967295u, "image/png", "huge.png")});
    CHECK(pick(request, "400 image exceeds maximum 14745600 pixels") == Picks{{1}});
    CHECK(pick(request, "400 image exceeds maximum 40000 pixels") == Picks{{1}});
}

TEST_CASE("A single media part is never singled out", "[media][rejection]") {
    CHECK(pick(request_with({image(9000, 9000, "image/png", "huge.png")}), "400 image exceeds 8000 pixels") == kAll);
}

TEST_CASE("Rejected media becomes a placeholder naming the provider's reason", "[media][rejection]") {
    auto request = request_with({image(100, 100, "image/jpeg", "/tmp/ok.jpg"), image(100, 100, "image/gif", "/tmp/anim.gif")});
    Message tool{.role = "tool", .content = "read", .tool_call_id = "call_1"};
    tool.content_parts.push_back(image(10, 10, "image/png", "/tmp/shot.png"));
    request.messages.push_back(std::move(tool));

    const std::vector<MediaPartRef> targeted{{0, 1}};
    CHECK(omit_rejected_media(request, targeted, "unsupported media type: image/gif") == 1);
    const auto& user = request.messages[0].content_parts;
    REQUIRE(user.size() == 2);
    CHECK(user[0].type == ContentPartType::Image);
    CHECK(user[1].type == ContentPartType::Text);
    CHECK(user[1].text
          == "[Omitted image file: \"anim.gif\". The model endpoint rejected the request with HTTP 400 "
             "(unsupported media type: image/gif), so this image was omitted to let the request continue.]");

    // With no parts named, every remaining media part goes, tool results included.
    CHECK(omit_rejected_media(request, {}, "HTTP 400") == 2);
    CHECK(request.messages[0].content_parts[0].type == ContentPartType::Text);
    CHECK(request.messages[1].content_parts.empty());
    CHECK_THAT(request.messages[1].content, ContainsSubstring("[Omitted image file: \"shot.png\""));
}
