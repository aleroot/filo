#pragma once

#include <string>
#include <string_view>

/// Reading the text of an HTML page: a fetched page, or the error page a
/// proxy answers with instead of an API's JSON.
namespace core::utils::html {

/// Whether @p body is HTML, by its Content-Type or its opening bytes.
[[nodiscard]] bool looks_like_html(std::string_view content_type, std::string_view body);

/// Whether @p body is a whole HTML document: HTML that also opens with a
/// tag, so a JSON or text body that merely quotes `<html>` is not one.
[[nodiscard]] bool is_html_document(std::string_view content_type, std::string_view body);

/// The common named entities (&amp; &lt; &gt; &quot; &#39; &nbsp;) decoded.
[[nodiscard]] std::string decode_entities(std::string text);

/// The page's visible text: scripts, styles and tags removed, entities
/// decoded, whitespace collapsed. Rewrites @p html in place.
[[nodiscard]] std::string to_text(std::string html);

} // namespace core::utils::html
