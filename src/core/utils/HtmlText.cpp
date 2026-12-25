#include "HtmlText.hpp"

#include "StringUtils.hpp"

#include <algorithm>
#include <cstring>

namespace core::utils::html {

namespace {

// A page may be megabytes. Every step below rewrites it in place, since none
// of them makes text longer: no lowered copy of the page per pass, and no
// erase()/replace() per match, which shifted the rest of the page each time
// and took seconds on entity- or script-heavy pages.

/// Replaces every @p from with the shorter @p to, left to right.
void replace_all(std::string& text, std::string_view from, std::string_view to) {
    std::size_t write = 0;
    std::size_t read = 0;
    for (std::size_t match = text.find(from); ; match = text.find(from, read)) {
        const std::size_t keep_end = match == std::string::npos ? text.size() : match;
        std::memmove(text.data() + write, text.data() + read, keep_end - read);
        write += keep_end - read;
        if (match == std::string::npos) break;
        std::memcpy(text.data() + write, to.data(), to.size());
        write += to.size();
        read = match + from.size();
    }
    text.resize(write);
}

void erase_tag_blocks(std::string& html,
                      std::string_view open_tag,
                      std::string_view close_tag) {
    const str::CaseInsensitiveAsciiSearcher open(open_tag);
    const str::CaseInsensitiveAsciiSearcher close(close_tag);
    std::size_t write = 0;
    std::size_t read = 0;
    for (std::size_t begin = open.find(html); ; begin = open.find(html, read)) {
        const std::size_t keep_end = begin == std::string::npos ? html.size() : begin;
        std::memmove(html.data() + write, html.data() + read, keep_end - read);
        write += keep_end - read;
        if (begin == std::string::npos) break;
        const auto end = close.find(html, begin);
        read = end == std::string::npos ? html.size() : end + close_tag.size();
    }
    html.resize(write);
}

} // namespace

bool looks_like_html(std::string_view content_type, std::string_view body) {
    const std::string_view preview = body.substr(0, std::min<std::size_t>(body.size(), 512));
    return str::contains_case_insensitive(content_type, "text/html")
        || str::contains_case_insensitive(preview, "<html")
        || str::contains_case_insensitive(preview, "<!doctype html");
}

bool is_html_document(std::string_view content_type, std::string_view body) {
    const auto first = body.find_first_not_of(" \t\r\n");
    return first != std::string_view::npos && body[first] == '<'
        && looks_like_html(content_type, body);
}

std::string decode_entities(std::string text) {
    replace_all(text, "&amp;", "&");
    replace_all(text, "&lt;", "<");
    replace_all(text, "&gt;", ">");
    replace_all(text, "&quot;", "\"");
    replace_all(text, "&#39;", "'");
    replace_all(text, "&nbsp;", " ");
    return text;
}

std::string to_text(std::string html) {
    erase_tag_blocks(html, "<script", "</script>");
    erase_tag_blocks(html, "<style", "</style>");
    erase_tag_blocks(html, "<noscript", "</noscript>");

    // Tags become single spaces, so the text never outgrows the page.
    std::size_t write = 0;
    bool in_tag = false;
    for (const char ch : html) {
        if (ch == '<') {
            in_tag = true;
            html[write++] = ' ';
            continue;
        }
        if (ch == '>') {
            in_tag = false;
            html[write++] = ' ';
            continue;
        }
        if (!in_tag) html[write++] = ch;
    }
    html.resize(write);
    html = decode_entities(std::move(html));
    str::collapse_ascii_whitespace(html);
    return html;
}

} // namespace core::utils::html
