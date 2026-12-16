#include "MediaRejection.hpp"

#include "core/utils/Base64.hpp"
#include "core/utils/ImageHeader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <utility>

namespace core::llm {

namespace {

constexpr std::size_t kMaxReasonLength = 400;        // MAX_REJECTION_REASON_LENGTH
constexpr std::size_t kMaxSelectorMessage = 4096;    // MAX_SELECTOR_MESSAGE_LENGTH
constexpr std::size_t kMinSecretLength = 8;          // MIN_SECRET_REDACTION_LENGTH
constexpr long long kMaxSingleEdgePixels = 65'536;   // MAX_SINGLE_EDGE_PIXEL_LIMIT
constexpr std::size_t kHeaderBytes = 64 * 1024;

using std::regex;
constexpr auto kIcase = std::regex::ECMAScript | std::regex::icase;

// `[x×]` with × spelled as its UTF-8 bytes.
constexpr std::string_view kTimes = "(?:x|\xC3\x97)";

[[nodiscard]] char lower(char c) noexcept {
    return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
}

[[nodiscard]] std::string to_lower(std::string_view text) {
    std::string out(text);
    for (char& c : out) c = lower(c);
    return out;
}

[[nodiscard]] bool is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

[[nodiscard]] std::string collapse_whitespace(std::string_view text) {
    std::string out;
    bool space = false;
    for (const char c : text) {
        if (is_space(c)) {
            space = true;
            continue;
        }
        if (space && !out.empty()) out += ' ';
        space = false;
        out += c;
    }
    return out;
}

[[nodiscard]] std::string replace_all(std::string text, std::string_view from, std::string_view to) {
    if (from.empty()) return text;
    for (std::size_t pos = text.find(from); pos != std::string::npos; pos = text.find(from, pos + to.size())) {
        text.replace(pos, from.size(), to);
    }
    return text;
}

[[nodiscard]] std::string escape_regex(std::string_view text) {
    std::string out;
    for (const char c : text) {
        if (std::string_view(".*+?^${}()|[]\\/").find(c) != std::string_view::npos) out += '\\';
        out += c;
    }
    return out;
}

[[nodiscard]] std::string redact_configured_secrets(std::string message, std::span<const std::string> secrets) {
    std::set<std::string> unique;
    for (const auto& raw : secrets) {
        std::string trimmed = collapse_whitespace(raw);
        if (trimmed.empty()) continue;
        unique.insert(trimmed);
        // A bearer header's token can be echoed alone.
        if (trimmed.size() > 7 && to_lower(trimmed.substr(0, 7)) == "bearer ") unique.insert(trimmed.substr(7));
    }
    std::vector<std::string> sorted(unique.begin(), unique.end());
    std::ranges::sort(sorted, [](const auto& a, const auto& b) { return a.size() > b.size(); });
    for (const auto& secret : sorted) {
        if (message.find(secret) == std::string::npos) continue;
        if (secret.size() < kMinSecretLength) {
            // Short values are common substrings: only a value after : or =.
            const regex value("([:=]\\s*(?:\\\\?[\"'])?)" + escape_regex(secret) + "(?![\\w-])");
            message = std::regex_replace(message, value, "$1<redacted>");
        } else {
            message = replace_all(std::move(message), secret, "<redacted>");
        }
    }
    return message;
}

[[nodiscard]] std::string redact_echoed_credentials(const std::string& message) {
    static const regex kHeader(
        "\\b(authorization|proxy-authorization|x-api-key|api[-_]?key)((?:\\\\?[\"'])?\\s*[:=]\\s*(?:\\\\?[\"'])?)"
        "(?:[a-z][\\w.+-]*\\s+)?[^\\\\\"',;)\\s]+",
        kIcase);
    static const regex kBearer("\\b(bearer)\\s+[\\w.~+/=-]{16,}", kIcase);
    static const regex kSecretKey("\\bsk-[a-z0-9_-]{16,}\\b", kIcase);
    // redactProxyCredentials: user:password in a URL.
    static const regex kUrlCredentials("([a-z][a-z0-9+.-]*://)[^/\\s:@]+:[^/\\s@]+@", kIcase);
    std::string out = std::regex_replace(message, kUrlCredentials, "$1<redacted>@");
    // Signed media URLs carry their credential in the query string.
    static const regex kQueryCredential(
        "([?&](?:[a-z0-9_.-]*(?:signature|token|secret|credential|password|api[-_]?key)[a-z0-9_.-]*"
        "|sig|key|auth)=)[^&\\s\"'<>]+",
        kIcase);
    out = std::regex_replace(out, kQueryCredential, "$1<redacted>");
    out = std::regex_replace(out, kHeader, "$1$2<redacted>");
    out = std::regex_replace(out, kBearer, "$1 <redacted>");
    return std::regex_replace(out, kSecretKey, "<redacted>");
}

// ── Candidates ──────────────────────────────────────────────────────────────

struct Dims {
    long long width = 0;
    long long height = 0;
};

/// width * height > limit, for a header that may state dimensions near the
/// 32-bit maximum, without overflowing.
[[nodiscard]] bool area_exceeds(Dims dims, long long limit) noexcept {
    return dims.width > 0 && dims.height > 0 && limit / dims.height < dims.width;
}

struct Candidate {
    MediaPartRef ref;
    std::string mime;
    std::string name;
    std::optional<Dims> dims;
};

[[nodiscard]] std::string part_mime(const ContentPart& part) {
    std::string mime = part.mime_type;
    const std::string_view url = part.url;
    if (mime.empty() && url.starts_with("data:")) {
        const auto end = url.find_first_of(";,");
        if (end != std::string_view::npos) mime = std::string(url.substr(5, end - 5));
    }
    if (const auto semicolon = mime.find(';'); semicolon != std::string::npos) mime.resize(semicolon);
    mime = to_lower(collapse_whitespace(mime));
    if (mime.empty()) {
        mime = part.type == ContentPartType::Video ? "video/*"
             : part.type == ContentPartType::Audio ? "audio/*" : "image/*";
    }
    return mime;
}

[[nodiscard]] std::string part_name(const ContentPart& part) {
    if (part.path.empty()) return {};
    return std::filesystem::path(part.path).filename().string();
}

[[nodiscard]] std::optional<Dims> image_dims(const ContentPart& part) {
    if (part.type != ContentPartType::Image) return std::nullopt;
    std::string head;
    const std::string_view url = part.url;
    if (url.starts_with("data:")) {
        const auto comma = url.find(',');
        if (comma == std::string_view::npos) return std::nullopt;
        std::string encoded(url.substr(comma + 1, kHeaderBytes / 3 * 4));
        encoded.resize(encoded.size() / 4 * 4);
        auto bytes = core::utils::Base64::decode(encoded);
        if (!bytes) return std::nullopt;
        head = std::move(*bytes);
    } else if (!part.media_file().empty()) {
        std::ifstream input(part.media_file(), std::ios::binary);
        if (!input) return std::nullopt;
        head.resize(kHeaderBytes);
        input.read(head.data(), static_cast<std::streamsize>(head.size()));
        head.resize(static_cast<std::size_t>(input.gcount()));
    }
    const auto header = core::utils::image::sniff(head);
    if (!header || header->width == 0 || header->height == 0) return std::nullopt;
    return Dims{header->width, header->height};
}

[[nodiscard]] std::vector<Candidate> collect_candidates(const ChatRequest& request,
                                                        MediaDegradationOptions kinds) {
    std::vector<Candidate> candidates;
    for (std::size_t m = 0; m < request.messages.size(); ++m) {
        const auto& message = request.messages[m];
        // Only user-side content and tool results carry media on the wire.
        if (message.role == "assistant") continue;
        for (std::size_t p = 0; p < message.content_parts.size(); ++p) {
            const auto& part = message.content_parts[p];
            if (!degrades_media_part(part, kinds)) continue;
            candidates.push_back(Candidate{
                .ref = {m, p}, .mime = part_mime(part), .name = part_name(part), .dims = image_dims(part)});
        }
    }
    return candidates;
}

// ── Text helpers ────────────────────────────────────────────────────────────

[[nodiscard]] long long parse_positive(const std::string& raw) {
    long long value = 0;
    for (const char c : raw) {
        if (c == ',' || c == '_') continue;
        if (c < '0' || c > '9') break;
        if (value > 1'000'000'000'000LL) return 0;
        value = value * 10 + (c - '0');
    }
    return value;
}

[[nodiscard]] bool in_name_set(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' || c == '_'
        || c == '-';
}

/// mentionsFilename: @p name as a whole token; a trailing run of dots ends
/// the sentence, not the name.
[[nodiscard]] bool mentions_filename(std::string_view text, std::string_view name) {
    if (name.size() < 4 || name.find('.') == std::string_view::npos || name.find('/') != std::string_view::npos) {
        return false;
    }
    const std::string haystack = to_lower(text);
    const std::string needle = to_lower(name);
    for (std::size_t pos = haystack.find(needle); pos != std::string::npos; pos = haystack.find(needle, pos + 1)) {
        if (pos > 0 && in_name_set(haystack[pos - 1])) continue;
        std::size_t end = pos + needle.size();
        if (end == haystack.size() || !in_name_set(haystack[end])) return true;
        if (haystack[end] != '.') continue;
        while (end < haystack.size() && haystack[end] == '.') ++end;
        if (end == haystack.size() || !in_name_set(haystack[end])) return true;
    }
    return false;
}

struct Span {
    std::size_t start = 0;
    std::size_t end = 0;
};

[[nodiscard]] bool is_major_break(char c) noexcept {
    return c == '.' || c == ';' || c == '(' || c == ')' || c == '\n';
}

[[nodiscard]] bool is_word(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

/// splitMajorClauseSubClauses: the `[.;()\n]` clause around @p index, split
/// on non-numeric commas and `and`, keeping MIME lists and axis pairs whole.
[[nodiscard]] std::pair<std::vector<Span>, std::size_t> sub_clauses(std::string_view text, std::size_t index) {
    static const regex kEndsWithMime("\\b(?:image|audio|video|application)/[a-z0-9.+-]+(?:\\s*,)?\\s*$", kIcase);
    static const regex kStartsWithMime("^\\s*(?:and\\s+)?(?:image|audio|video|application)/[a-z0-9.+-]+\\b", kIcase);
    std::size_t major_start = index;
    while (major_start > 0 && !is_major_break(text[major_start - 1])) --major_start;
    std::size_t major_end = index;
    while (major_end < text.size() && !is_major_break(text[major_end])) ++major_end;
    const std::string major(text.substr(major_start, major_end - major_start));

    std::vector<Span> spans;
    std::size_t segment_start = 0;
    for (std::size_t i = 0; i < major.size(); ++i) {
        std::size_t length = 0;
        bool comma = false;
        if (major[i] == ',') {
            const bool digit_before = i > 0 && std::isdigit(static_cast<unsigned char>(major[i - 1]));
            const bool digit_after = i + 1 < major.size() && std::isdigit(static_cast<unsigned char>(major[i + 1]));
            if (digit_before || digit_after) continue;
            length = 1;
            comma = true;
        } else if (to_lower(major.substr(i, 3)) == "and" && (i == 0 || !is_word(major[i - 1]))
                   && (i + 3 == major.size() || !is_word(major[i + 3]))) {
            length = 3;
        } else {
            continue;
        }
        const std::string left = major.substr(0, i);
        const std::string right = major.substr(i + length);
        const bool left_mime = std::regex_search(left, kEndsWithMime);
        const bool right_mime = std::regex_search(right, kStartsWithMime);
        const bool split = comma ? !(left_mime && right_mime) : left_mime != right_mime;
        if (split) {
            spans.push_back({major_start + segment_start, major_start + i});
            segment_start = i + length;
        }
        i += length - 1;
    }
    spans.push_back({major_start + segment_start, major_end});
    std::size_t current = spans.size() - 1;
    for (std::size_t i = 0; i < spans.size(); ++i) {
        if (index <= spans[i].end) {
            current = i;
            break;
        }
    }
    return {std::move(spans), current};
}

/// sliceSentence: the sentence around @p index.
[[nodiscard]] std::string slice_sentence(std::string_view text, std::size_t index) {
    std::size_t start = index;
    while (start > 0) {
        const char c = text[start - 1];
        if (c == ';' || c == '\n') break;
        if (c == '.' && (start == text.size() || is_space(text[start]))) break;
        --start;
    }
    std::size_t end = index;
    while (end < text.size()) {
        const char c = text[end];
        if (c == ';' || c == '\n') break;
        if (c == '.' && (end + 1 == text.size() || is_space(text[end + 1]))) break;
        ++end;
    }
    return std::string(text.substr(start, end - start));
}

/// The start of the last match of @p pattern in @p text, or -1.
[[nodiscard]] long long last_match(const std::string& text, const regex& pattern) {
    long long last = -1;
    for (auto it = std::sregex_iterator(text.begin(), text.end(), pattern); it != std::sregex_iterator(); ++it) {
        last = it->position(0);
    }
    return last;
}

/// The last allow-list cue before a MIME type. `supported` and `allowed`
/// count only when not preceded by `not` (Qwen Code's lookbehind).
[[nodiscard]] long long last_allow_cue(const std::string& text) {
    static const regex kAllow(
        "\\b(?:supported|allowed|valid|accepted|only|must\\s+be|expected|convert\\s+to|use)\\b", kIcase);
    static const regex kNotBefore("not\\s+$", kIcase);
    long long last = -1;
    for (auto it = std::sregex_iterator(text.begin(), text.end(), kAllow); it != std::sregex_iterator(); ++it) {
        const std::string word = to_lower(it->str(0));
        if ((word == "supported" || word == "allowed")
            && std::regex_search(text.substr(0, static_cast<std::size_t>(it->position(0))), kNotBefore)) {
            continue;
        }
        last = it->position(0);
    }
    return last;
}

[[nodiscard]] std::vector<std::string> split_clauses(const std::string& text) {
    std::vector<std::string> clauses;
    std::string current;
    for (const char c : text) {
        if (is_major_break(c)) {
            if (!current.empty()) clauses.push_back(std::exchange(current, {}));
        } else {
            current += c;
        }
    }
    if (!current.empty()) clauses.push_back(std::move(current));
    return clauses;
}

using MimeSet = std::set<std::string>;

[[nodiscard]] bool in_scope(const std::optional<MimeSet>& scope, const std::string& mime) {
    return !scope || scope->contains(mime);
}

[[nodiscard]] std::string top_type(const std::string& mime) {
    return mime.substr(0, mime.find('/'));
}

} // namespace

std::string format_media_rejection_reason(std::string_view error_message, std::span<const std::string> secrets) {
    std::string base = collapse_whitespace(error_message);
    if (base.starts_with("400 ")) base.erase(0, 4);
    std::string cleaned = redact_echoed_credentials(redact_configured_secrets(std::move(base), secrets));
    if (cleaned.empty()) return "HTTP 400";
    if (cleaned.size() > kMaxReasonLength) {
        cleaned.resize(kMaxReasonLength - 3);
        // Never cut a UTF-8 sequence in half.
        while (!cleaned.empty() && (static_cast<unsigned char>(cleaned.back()) & 0xC0) == 0x80) cleaned.pop_back();
        if (!cleaned.empty() && static_cast<unsigned char>(cleaned.back()) >= 0xC0) cleaned.pop_back();
        cleaned += "...";
    }
    return cleaned;
}

std::optional<std::vector<MediaPartRef>> select_rejected_media_parts(
    const ChatRequest& request, std::string_view error_message, MediaDegradationOptions kinds) {
    const auto candidates = collect_candidates(request, kinds);
    if (candidates.size() <= 1) return std::nullopt;
    // Do not infer a subset from a truncated diagnostic.
    if (error_message.size() > kMaxSelectorMessage) return std::nullopt;
    // URLs in upstream fetch errors must not condemn matching user images.
    static const regex kUrl("https?://[^\\s\"'<>()]+", kIcase);
    const std::string text = std::regex_replace(std::string(error_message), kUrl, " ");
    if (collapse_whitespace(text).empty()) return std::nullopt;

    static const regex kMime("\\b(?:image|audio|video|application)/[a-z0-9.+-]+\\b", kIcase);
    static const regex kNegativeAfter("^\\s*(?:is\\s+)?(not\\s+supported|unsupported|not\\s+allowed|invalid)\\b",
                                      kIcase);
    static const regex kLimitBeforeDims(
        std::string("(?:\\b(?:limit|max(?:imum)?|min(?:imum)?|exceed\\w*|up to|at most|at least)\\b|<=?|>=?)"
                    "[^.\\n;,]{0,48}?\\b\\d{1,6}\\s*")
            + std::string(kTimes) + "\\s*\\d{1,6}\\b",
        kIcase);
    static const regex kLimitAfterDims(
        std::string("\\b\\d{1,6}\\s*") + std::string(kTimes) + "\\s*\\d{1,6}\\b\\s*(?:(?:px|pixels?)\\b\\s*)?"
            + "(?:or\\s+(?:smaller|less|fewer|below|under|larger|bigger|greater|more|above)|at\\s+(?:most|least)"
            + "|max(?:imum)?|min(?:imum)?|limit|(?:is|are)\\s+(?:the\\s+)?(?:max(?:imum)?|min(?:imum)?|upper\\s+limit|limit))\\b",
        kIcase);
    static const regex kPerFileCue(
        std::string("\\b(?:dimensions?|decode\\w*|corrupt\\w*|damaged|truncated)\\b|\\b\\d{1,6}\\s*") + std::string(kTimes) + "\\s*\\d{1,6}\\b",
        kIcase);
    static const regex kNegativeBefore(
        "\\b(?:unsupported|invalid|not\\s+supported|not\\s+allowed|disallowed|rejected)\\b", kIcase);
    static const regex kAllowAfter("\\b(?:are|is)\\s+(?:supported|allowed|accepted)\\b", kIcase);
    static const regex kAllowSegment("\\b(?:supported|allowed|valid|accepted|only|must\\s+be|expected)\\b", kIcase);
    static const regex kInvalidStart("^invalid\\b", kIcase);

    MimeSet rejected_mimes;
    MimeSet invalid_mimes;
    std::set<std::string> rejected_top;
    std::map<std::string, MimeSet> allowed_by_type;
    for (const auto& clause : split_clauses(text)) {
        for (auto it = std::sregex_iterator(clause.begin(), clause.end(), kMime); it != std::sregex_iterator(); ++it) {
            const std::string normalized = to_lower(it->str(0));
            const std::string top = top_type(normalized);
            const auto position = static_cast<std::size_t>(it->position(0));
            const std::string before = clause.substr(0, position);
            const std::string after = clause.substr(position + it->length(0));
            std::smatch negative;
            const bool has_negative_after = std::regex_search(after, negative, kNegativeAfter);
            // A WxH governed by a limit word states policy, not one file's size.
            const std::string policy_free = std::regex_replace(
                std::regex_replace(after, kLimitBeforeDims, " "), kLimitAfterDims, " ");
            const bool per_file = std::regex_search(policy_free, kPerFileCue);
            const long long last_negative = last_match(before, kNegativeBefore);
            const long long last_allow = last_allow_cue(before);
            const bool allow_after = std::regex_search(after, kAllowAfter);
            const bool allow_list = !has_negative_after
                && (last_allow > last_negative || (last_negative == -1 && allow_after));
            if (allow_list) {
                const std::string segment = last_allow >= 0 ? before.substr(static_cast<std::size_t>(last_allow)) : clause;
                if (std::regex_search(segment, kAllowSegment) || allow_after) {
                    allowed_by_type[top].insert(normalized);
                }
            } else if (!per_file && (has_negative_after || last_negative >= 0)) {
                // "Invalid" may name one file: resolved after every other match.
                const bool last_is_invalid = last_negative >= 0
                    && std::regex_search(before.substr(static_cast<std::size_t>(last_negative)), kInvalidStart);
                const bool invalid = has_negative_after
                    ? to_lower(negative.str(1)) == "invalid" && (last_negative < 0 || last_is_invalid)
                    : last_is_invalid;
                (invalid ? invalid_mimes : rejected_mimes).insert(normalized);
                rejected_top.insert(top);
            }
        }
    }

    const auto scoped_mimes = [&](Span span) {
        MimeSet mimes;
        const std::string slice = text.substr(span.start, span.end - span.start);
        for (auto it = std::sregex_iterator(slice.begin(), slice.end(), kMime); it != std::sregex_iterator(); ++it) {
            const std::string normalized = to_lower(it->str(0));
            const auto allowed = allowed_by_type.find(top_type(normalized));
            const bool only_allow_listed = allowed != allowed_by_type.end() && allowed->second.contains(normalized)
                && !rejected_mimes.contains(normalized) && !invalid_mimes.contains(normalized);
            if (!only_allow_listed) mimes.insert(normalized);
        }
        return mimes;
    };
    const auto clause_mimes = [&](const std::vector<Span>& spans, std::size_t current) -> std::optional<MimeSet> {
        for (std::size_t i = current + 1; i-- > 0;) {
            auto mimes = scoped_mimes(spans[i]);
            if (!mimes.empty()) return mimes;
        }
        return std::nullopt;
    };

    struct AreaLimit {
        long long limit;
        std::optional<MimeSet> mimes;
    };
    enum class Axis { Width, Height, Both };
    struct EdgeLimit {
        long long limit;
        Axis axis;
        std::optional<MimeSet> mimes;
    };
    struct FallbackArea {
        long long limit;
        std::optional<MimeSet> mimes;
        bool matched_as_edge = false;
        std::set<std::size_t> area_candidates;
    };
    std::vector<AreaLimit> area_limits;
    std::vector<EdgeLimit> edge_limits;
    std::vector<FallbackArea> fallback_areas;

    struct LimitMatch {
        std::size_t start;
        std::size_t end;
        long long limit;
    };
    static const std::array<regex, 4> kLimitPatterns{
        regex("(?:limit|max(?:imum)?|exceed\\w*|up to|at most)\\b[^.\\n;,]*?\\b(\\d[\\d,_]*)\\s*(?:pixels?|px)\\b", kIcase),
        regex("\\b(\\d[\\d,_]*)\\s*(?:pixels?|px)\\b[^.\\n;,]*?\\b(?:limit|max(?:imum)?)\\b", kIcase),
        regex(std::string("(?:limit|max(?:imum)?|exceed\\w*|up to|at most)\\b[^.\\n;,]*?\\b(?:width|height)\\b"
              "(?:\\s*(?:of|is|:|<=?))?\\s*(\\d[\\d,_]*)\\b"
              "(?!\\s*(?:")
                  + std::string(kTimes)
                  + "|bytes?|kb|mb|gb|kib|mib|gib|%|ms|sec|seconds?)\\b)",
              kIcase),
        regex(std::string("\\b(?:width|height)\\b[^.\\n;,]*?\\b(?:limit|max(?:imum)?|exceed\\w*|up to|at most)\\b"
              "(?:\\s*(?:of|is|:|<=?))?\\s*(\\d[\\d,_]*)\\b"
              "(?!\\s*(?:")
                  + std::string(kTimes)
                  + "|bytes?|kb|mb|gb|kib|mib|gib|%|ms|sec|seconds?)\\b)",
              kIcase),
    };
    std::map<std::size_t, LimitMatch> limits_by_number_end;
    for (const auto& pattern : kLimitPatterns) {
        for (auto it = std::sregex_iterator(text.begin(), text.end(), pattern); it != std::sregex_iterator(); ++it) {
            const long long limit = parse_positive(it->str(1));
            if (limit <= 0) continue;
            const auto start = static_cast<std::size_t>(it->position(0));
            const auto end = start + static_cast<std::size_t>(it->length(0));
            const auto number_offset = it->str(0).rfind(it->str(1));
            const auto number_end = start + number_offset + it->str(1).size();
            limits_by_number_end.try_emplace(number_end, LimitMatch{start, end, limit});
        }
    }
    std::vector<LimitMatch> ordered_limits;
    for (const auto& [_, match] : limits_by_number_end) ordered_limits.push_back(match);
    std::ranges::stable_sort(ordered_limits, {}, &LimitMatch::start);

    static const regex kAreaWord("\\b(?:area|total)\\b", kIcase);
    static const regex kEdgeWord("\\b(?:width|height|edge|side)\\b", kIcase);
    static const regex kDimensionsWord("\\bdimensions?\\b", kIcase);
    static const regex kWidthWord("\\bwidth\\b", kIcase);
    static const regex kHeightWord("\\bheight\\b", kIcase);
    static const regex kSecondAxis("^\\s*(?:and|,)\\s*(width|height)\\s+(\\d[\\d,_]*)\\s*(?:pixels?|px)\\b", kIcase);
    std::size_t previous_limit_end = 0;
    for (const auto& [start, end, limit] : ordered_limits) {
        const auto [spans, current] = sub_clauses(text, start);
        const std::size_t window_start = std::max(spans[current].start, previous_limit_end);
        const std::string segment = window_start < end ? text.substr(window_start, end - window_start) : std::string();
        previous_limit_end = std::max(previous_limit_end, end);
        auto mimes = clause_mimes(spans, current);
        const bool area = std::regex_search(segment, kAreaWord);
        // An explicit axis word pins the cap to a side; a bare "dimensions"
        // implies an edge only when the number fits one.
        const bool edge = std::regex_search(segment, kEdgeWord)
            || (!area && limit <= kMaxSingleEdgePixels && std::regex_search(segment, kDimensionsWord));
        if (edge || (!area && limit <= kMaxSingleEdgePixels)) {
            if (!edge) fallback_areas.push_back({limit, mimes});
            const bool by_width = std::regex_search(segment, kWidthWord);
            const bool by_height = std::regex_search(segment, kHeightWord);
            edge_limits.push_back({limit, by_width == by_height ? Axis::Both : by_width ? Axis::Width : Axis::Height, mimes});
            // One maximum can govern both axes ("max width ... and height ...").
            if (by_width != by_height) {
                const std::string rest = text.substr(end);
                std::smatch next;
                if (std::regex_search(rest, next, kSecondAxis)) {
                    const bool width = to_lower(next.str(1)) == "width";
                    const long long cap = parse_positive(next.str(2));
                    if (cap > 0 && width != by_width) {
                        edge_limits.push_back({cap, width ? Axis::Width : Axis::Height, mimes});
                    }
                }
            }
        } else {
            area_limits.push_back({limit, mimes});
        }
    }

    struct Reported {
        Dims dims;
        std::optional<MimeSet> mimes;
        std::string sentence;
    };
    struct ScopedDims {
        Dims dims;
        std::optional<MimeSet> mimes;
    };
    std::vector<Reported> reported;
    std::vector<ScopedDims> max_dims;
    std::vector<ScopedDims> min_dims;
    static const regex kDims(std::string("\\b(\\d{1,6})\\s*") + std::string(kTimes) + "\\s*(\\d{1,6})\\b", kIcase);
    static const regex kMaxPrefix("(?:(?:limit|max(?:imum)?|exceed\\w*|up to|at most)\\b|<=?)[^.\\n;,]*$", kIcase);
    static const regex kMinPrefix("(?:(?:min(?:imum)?|at least)\\b|>=?)[^.\\n;,]*$", kIcase);
    static const regex kMaxSuffix(
        "^\\s*(?:(?:px|pixels?)\\b\\s*)?(?:or\\s+(?:smaller|less|fewer|below|under)|at\\s+most|max(?:imum)?|limit"
        "|(?:is|are)\\s+(?:the\\s+)?(?:max(?:imum)?|upper\\s+limit|limit))\\b",
        kIcase);
    static const regex kMinSuffix(
        "^\\s*(?:(?:px|pixels?)\\b\\s*)?(?:or\\s+(?:larger|bigger|greater|more|above)|at\\s+least|min(?:imum)?"
        "|(?:is|are)\\s+(?:the\\s+)?min(?:imum)?)\\b",
        kIcase);
    for (auto it = std::sregex_iterator(text.begin(), text.end(), kDims); it != std::sregex_iterator(); ++it) {
        const Dims dims{parse_positive(it->str(1)), parse_positive(it->str(2))};
        if (dims.width <= 0 || dims.height <= 0) continue;
        const auto index = static_cast<std::size_t>(it->position(0));
        const auto [spans, current] = sub_clauses(text, index);
        const Span span = spans[current];
        const std::string prefix = index > span.start ? text.substr(span.start, index - span.start) : std::string();
        const std::size_t after = index + static_cast<std::size_t>(it->length(0));
        const std::string suffix = span.end > after ? text.substr(after, span.end - after) : std::string();
        auto mimes = clause_mimes(spans, current);
        if (std::regex_search(prefix, kMaxPrefix) || std::regex_search(suffix, kMaxSuffix)) {
            max_dims.push_back({dims, std::move(mimes)});
        } else if (std::regex_search(prefix, kMinPrefix) || std::regex_search(suffix, kMinSuffix)) {
            min_dims.push_back({dims, std::move(mimes)});
        } else {
            reported.push_back({dims, std::move(mimes), slice_sentence(text, index)});
        }
    }

    // Dimensions stated beside a named file describe that file only.
    std::vector<const Candidate*> named;
    for (const auto& candidate : candidates) {
        if (!candidate.name.empty() && mentions_filename(text, candidate.name)) named.push_back(&candidate);
    }
    std::vector<Dims> named_dims;
    if (!reported.empty()) {
        for (const auto* candidate : named) {
            if (candidate->dims) named_dims.push_back(*candidate->dims);
        }
    }
    std::vector<Reported> unattributed;
    for (const auto& entry : reported) {
        const bool named_in_sentence = std::ranges::any_of(named, [&](const Candidate* candidate) {
            return mentions_filename(entry.sentence, candidate->name);
        });
        const bool matches_named = std::ranges::any_of(named_dims, [&](const Dims& dims) {
            return (dims.width == entry.dims.width && dims.height == entry.dims.height)
                || (dims.width == entry.dims.height && dims.height == entry.dims.width);
        });
        if (!named_in_sentence && !matches_named) unattributed.push_back(entry);
    }
    // A per-axis cap fixes the orientation of a reported WxH.
    const bool orientation_pinned = !max_dims.empty() || !min_dims.empty()
        || std::ranges::any_of(edge_limits, [](const EdgeLimit& limit) { return limit.axis != Axis::Both; });
    const bool needs_dims = !unattributed.empty() || !max_dims.empty() || !min_dims.empty() || !edge_limits.empty()
        || !area_limits.empty();

    std::set<std::size_t> matched;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const auto& candidate = candidates[i];
        const std::string top = top_type(candidate.mime);
        if (rejected_mimes.contains(candidate.mime)) {
            matched.insert(i);
        } else {
            const auto allowed = allowed_by_type.find(top);
            if (!rejected_top.contains(top) && allowed != allowed_by_type.end() && !allowed->second.empty()
                && !allowed->second.contains(candidate.mime)) {
                matched.insert(i);
            } else if (!candidate.name.empty() && mentions_filename(text, candidate.name)) {
                matched.insert(i);
            }
        }
        const bool already = matched.contains(i);
        if (!needs_dims || !candidate.dims || (already && fallback_areas.empty())) continue;
        const Dims dims = *candidate.dims;
        // Edge violations count even for parts already matched, so a small
        // ambiguous cap is not re-read as an area cap against valid siblings.
        for (auto& fallback : fallback_areas) {
            if (!in_scope(fallback.mimes, candidate.mime)) continue;
            if (dims.width > fallback.limit || dims.height > fallback.limit) {
                fallback.matched_as_edge = true;
            } else if (!already && area_exceeds(dims, fallback.limit)) {
                fallback.area_candidates.insert(i);
            }
        }
        if (already) continue;
        const bool matches_reported = std::ranges::any_of(unattributed, [&](const Reported& entry) {
            return in_scope(entry.mimes, candidate.mime)
                && ((dims.width == entry.dims.width && dims.height == entry.dims.height)
                    || (!orientation_pinned && dims.width == entry.dims.height && dims.height == entry.dims.width));
        });
        const bool over_dims = std::ranges::any_of(max_dims, [&](const ScopedDims& limit) {
            return in_scope(limit.mimes, candidate.mime)
                && (dims.width > limit.dims.width || dims.height > limit.dims.height);
        });
        const bool under_dims = std::ranges::any_of(min_dims, [&](const ScopedDims& limit) {
            return in_scope(limit.mimes, candidate.mime)
                && (dims.width < limit.dims.width || dims.height < limit.dims.height);
        });
        const bool over_edge = std::ranges::any_of(edge_limits, [&](const EdgeLimit& limit) {
            return in_scope(limit.mimes, candidate.mime)
                && ((limit.axis != Axis::Height && dims.width > limit.limit)
                    || (limit.axis != Axis::Width && dims.height > limit.limit));
        });
        const bool over_area = std::ranges::any_of(area_limits, [&](const AreaLimit& limit) {
            return in_scope(limit.mimes, candidate.mime) && area_exceeds(dims, limit.limit);
        });
        if (matches_reported || over_dims || under_dims || over_edge || over_area) matched.insert(i);
    }
    // An unqualified small cap is an area limit only when no image broke it
    // as an edge limit.
    for (const auto& fallback : fallback_areas) {
        if (!fallback.matched_as_edge) matched.insert(fallback.area_candidates.begin(), fallback.area_candidates.end());
    }
    if (!invalid_mimes.empty()) {
        for (const auto index : matched) invalid_mimes.erase(candidates[index].mime);
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            if (invalid_mimes.contains(candidates[i].mime)) matched.insert(i);
        }
    }

    if (matched.empty() || matched.size() >= candidates.size()) return std::nullopt;
    std::vector<MediaPartRef> parts;
    for (const auto index : matched) parts.push_back(candidates[index].ref);
    return parts;
}

std::size_t omit_rejected_media(ChatRequest& request, std::span<const MediaPartRef> parts,
                                std::string_view reason, MediaDegradationOptions kinds) {
    const auto placeholder = [&](const ContentPart& part) {
        const std::string_view kind = part.type == ContentPartType::Video ? "video"
                                    : part.type == ContentPartType::Audio ? "audio" : "image";
        std::string name = part_name(part);
        if (name.empty()) name = std::format("<{}>", kind);
        return std::format("[Omitted {} file: \"{}\". The model endpoint rejected the request with HTTP 400 ({}), "
                           "so this {} was omitted to let the request continue.]",
                           kind, name, reason, kind);
    };
    const auto selected = [&](std::size_t message, std::size_t part) {
        if (parts.empty()) return degrades_media_part(request.messages[message].content_parts[part], kinds)
            && request.messages[message].role != "assistant";
        return std::ranges::find(parts, MediaPartRef{message, part}) != parts.end();
    };
    std::size_t omitted = 0;
    for (std::size_t m = 0; m < request.messages.size(); ++m) {
        auto& message = request.messages[m];
        std::vector<bool> chosen(message.content_parts.size());
        for (std::size_t p = 0; p < chosen.size(); ++p) chosen[p] = selected(m, p);
        if (std::ranges::none_of(chosen, [](bool value) { return value; })) continue;
        std::vector<ContentPart> kept;
        for (std::size_t p = 0; p < message.content_parts.size(); ++p) {
            auto& part = message.content_parts[p];
            if (!chosen[p]) {
                kept.push_back(std::move(part));
                continue;
            }
            ++omitted;
            std::string text = placeholder(part);
            if (message.role == "tool") {
                // Tool results carry their text in `content`.
                if (!message.content.empty()) message.content += '\n';
                message.content += text;
            } else {
                kept.push_back(ContentPart::make_text(std::move(text)));
            }
        }
        message.content_parts = std::move(kept);
    }
    return omitted;
}

} // namespace core::llm
