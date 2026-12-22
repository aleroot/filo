#pragma once

#include "AsciiUtils.hpp"
#include "Hex.hpp"

#include <charconv>
#include <optional>
#include <string>
#include <unordered_map>
#include <string_view>

namespace core::utils::uri {

[[nodiscard]] inline bool percent_decode(std::string_view encoded, std::string& decoded_out) {
    decoded_out.clear();
    decoded_out.reserve(encoded.size());

    for (std::size_t i = 0; i < encoded.size(); ++i) {
        const char ch = encoded[i];
        if (ch != '%') {
            decoded_out.push_back(ch);
            continue;
        }
        if (i + 2 >= encoded.size()) {
            return false;
        }

        unsigned value = 0;
        const char* first = encoded.data() + i + 1;
        const char* last = first + 2;
        const auto [ptr, ec] = std::from_chars(first, last, value, 16);
        if (ec != std::errc{} || ptr != last || value > 0xFF) {
            return false;
        }

        decoded_out.push_back(static_cast<char>(value));
        i += 2;
    }
    return true;
}

/// Decodes one application/x-www-form-urlencoded component: `+` is a space
/// and `%XX` a byte. A `%` not followed by two hex digits is kept as is, so a
/// pasted value is never rejected.
[[nodiscard]] inline std::string form_decode(std::string_view encoded) {
    std::string out;
    out.reserve(encoded.size());
    for (std::size_t i = 0; i < encoded.size(); ++i) {
        const char ch = encoded[i];
        if (ch == '+') {
            out.push_back(' ');
            continue;
        }
        if (ch == '%' && i + 2 < encoded.size()) {
            const int hi = hex_digit_value(static_cast<unsigned char>(encoded[i + 1]));
            const int lo = hex_digit_value(static_cast<unsigned char>(encoded[i + 2]));
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(ch);
    }
    return out;
}

/// Appends @p ch to @p out as `%XX`.
inline void append_percent_encoded(std::string& out, unsigned char ch) {
    constexpr char kHex[] = "0123456789ABCDEF";
    out.push_back('%');
    out.push_back(kHex[(ch >> 4) & 0x0F]);
    out.push_back(kHex[ch & 0x0F]);
}

[[nodiscard]] inline std::string percent_encode_uri_path(std::string_view raw) {
    std::string out;
    out.reserve(raw.size() + 16);

    for (const unsigned char ch : raw) {
        const bool safe = ascii::is_alnum(ch)
            || ch == '-'
            || ch == '.'
            || ch == '_'
            || ch == '~'
            || ch == '/'
            || ch == ':';

        if (safe) {
            out.push_back(static_cast<char>(ch));
            continue;
        }

        append_percent_encoded(out, ch);
    }
    return out;
}

[[nodiscard]] inline std::string percent_encode_uri_query_component(std::string_view raw) {
    std::string out;
    out.reserve(raw.size() + 16);

    for (const unsigned char ch : raw) {
        const bool safe = ascii::is_alnum(ch)
            || ch == '-'
            || ch == '.'
            || ch == '_'
            || ch == '~';

        if (safe) {
            out.push_back(static_cast<char>(ch));
            continue;
        }

        append_percent_encoded(out, ch);
    }
    return out;
}

/// Appends `query_params` to `url` (using `?` or `&` as needed), percent-encoding
/// every key and value.
[[nodiscard]] inline std::string append_query_params(
    std::string url,
    const std::unordered_map<std::string, std::string>& query_params) {
    bool first = url.find('?') == std::string::npos;
    for (const auto& [key, value] : query_params) {
        url += first ? '?' : '&';
        url += percent_encode_uri_query_component(key);
        url += '=';
        url += percent_encode_uri_query_component(value);
        first = false;
    }
    return url;
}

/// @p url with the bytes a URL cannot carry literally percent-encoded after
/// its authority: spaces and other controls, non-ASCII bytes, the characters
/// RFC 3986 never allows (`"<>\^`{|}`), and a `%` not followed by two hex
/// digits. Reserved characters and existing `%XX` escapes stay as they are,
/// so an already valid URL comes back unchanged. A URL as a model writes it
/// (`?q=two words`) then reaches the server instead of being refused.
[[nodiscard]] inline std::string encode_unsafe_url_bytes(std::string_view url) {
    const std::size_t scheme_end = url.find("://");
    const std::size_t authority_start = scheme_end == std::string_view::npos ? 0 : scheme_end + 3;
    const std::size_t authority_end = url.find_first_of("/?#", authority_start);
    if (authority_end == std::string_view::npos) return std::string(url);

    constexpr std::string_view kNeverLiteral = "\"<>\\^`{|}";
    std::string out(url.substr(0, authority_end));
    out.reserve(url.size() + 16);
    for (std::size_t i = authority_end; i < url.size(); ++i) {
        const auto ch = static_cast<unsigned char>(url[i]);
        const bool escape_start = ch == '%' && i + 2 < url.size()
            && hex_digit_value(static_cast<unsigned char>(url[i + 1])) >= 0
            && hex_digit_value(static_cast<unsigned char>(url[i + 2])) >= 0;
        const bool unsafe = ch <= 0x20 || ch >= 0x7F
            || kNeverLiteral.find(static_cast<char>(ch)) != std::string_view::npos
            || (ch == '%' && !escape_start);
        if (!unsafe) {
            out.push_back(static_cast<char>(ch));
            continue;
        }
        append_percent_encoded(out, ch);
    }
    return out;
}

[[nodiscard]] inline std::optional<std::string_view> extract_http_host(std::string_view url) noexcept {
    std::size_t scheme_len = 0;
    if (ascii::istarts_with(url, "http://")) {
        scheme_len = 7;
    } else if (ascii::istarts_with(url, "https://")) {
        scheme_len = 8;
    } else {
        return std::nullopt;
    }

    const std::string_view rest = url.substr(scheme_len);
    if (rest.empty()) return std::nullopt;

    const std::size_t authority_end = rest.find_first_of("/?#");
    const std::string_view authority =
        authority_end == std::string_view::npos ? rest : rest.substr(0, authority_end);
    if (authority.empty()) return std::nullopt;

    if (authority.find('@') != std::string_view::npos) {
        // Reject userinfo to keep host matching strict and predictable.
        return std::nullopt;
    }

    if (authority.front() == '[') {
        const std::size_t closing_bracket = authority.find(']');
        if (closing_bracket == std::string_view::npos || closing_bracket == 1) {
            return std::nullopt;
        }

        if (closing_bracket + 1 < authority.size()) {
            if (authority[closing_bracket + 1] != ':'
                || closing_bracket + 2 >= authority.size()) {
                return std::nullopt;
            }
        }

        return authority.substr(1, closing_bracket - 1);
    }

    const std::size_t colon = authority.find(':');
    if (colon == 0) return std::nullopt;
    if (colon != std::string_view::npos && colon + 1 >= authority.size()) {
        return std::nullopt;
    }
    return colon == std::string_view::npos ? authority : authority.substr(0, colon);
}

[[nodiscard]] inline bool is_loopback_host(std::string_view host) noexcept {
    return ascii::iequals(host, "localhost")
        || host == "127.0.0.1"
        || host == "::1"
        || host == "[::1]";
}

[[nodiscard]] inline bool is_loopback_http_url(std::string_view url) noexcept {
    const auto host = extract_http_host(url);
    return host.has_value() && is_loopback_host(*host);
}

/// Whether a URL names its host the way a public site does. False for every IP
/// literal, single-label names and the suffixes reserved for private networks,
/// so an internal address is not handed to a third party.
[[nodiscard]] inline bool is_public_http_url(std::string_view url) noexcept {
    const auto extracted = extract_http_host(url);
    if (!extracted.has_value()) return false;
    std::string_view host = *extracted;
    if (host.ends_with('.')) host.remove_suffix(1);
    const auto dot = host.rfind('.');
    if (dot == std::string_view::npos || dot + 1 == host.size()) return false;
    // No top-level domain starts with a digit; every dotted IPv4 form ends so.
    if (host.front() == '[' || (host[dot + 1] >= '0' && host[dot + 1] <= '9')) return false;
    for (const std::string_view suffix :
         {".local", ".localhost", ".internal", ".intranet", ".lan", ".home", ".corp", ".home.arpa"}) {
        if (ascii::iends_with(host, suffix)) return false;
    }
    return true;
}

} // namespace core::utils::uri
