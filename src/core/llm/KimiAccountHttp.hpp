#pragma once
#include <cpr/cprtypes.h>
#include <optional>
#include <string>
#include <string_view>

namespace core::llm {

/// Reads one of the small JSON documents a Kimi Code endpoint serves beside
/// the chat API (`/usages`, `/me`, `/client_configs`), with a chat request's
/// own headers. GET, or POST when @p json_body is given. Bounded in time and
/// size; empty unless the endpoint answered 200.
[[nodiscard]] std::string read_kimi_account_document(
    std::string_view base_url, std::string_view path, const cpr::Header& request_headers,
    std::optional<std::string_view> json_body = std::nullopt);

} // namespace core::llm
