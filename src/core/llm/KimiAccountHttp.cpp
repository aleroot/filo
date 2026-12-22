#include "KimiAccountHttp.hpp"

#include <cpr/cpr.h>

#include <cstdint>

namespace core::llm {
namespace {
constexpr std::size_t kMaxBodyBytes = 256 * 1024;
} // namespace

std::string read_kimi_account_document(std::string_view base_url, std::string_view path,
                                       const cpr::Header& request_headers,
                                       std::optional<std::string_view> json_body) {
    while (base_url.ends_with('/')) base_url.remove_suffix(1);
    cpr::Header headers = request_headers;
    headers["Accept"] = "application/json";
    if (json_body) headers["Content-Type"] = "application/json";
    else headers.erase("Content-Type");

    std::string body;
    cpr::Session session;
    session.SetUrl(cpr::Url{std::string(base_url) + std::string(path)});
    session.SetHeader(headers);
    session.SetTimeout(cpr::Timeout{5000});
    session.SetConnectTimeout(cpr::ConnectTimeout{3000});
    session.SetRedirect(cpr::Redirect{false});
    session.SetWriteCallback(cpr::WriteCallback{[&](std::string_view bytes, intptr_t) {
        if (bytes.size() > kMaxBodyBytes - body.size()) return false;
        body.append(bytes);
        return true;
    }});
    if (json_body) session.SetBody(cpr::Body{std::string(*json_body)});
    const auto response = json_body ? session.Post() : session.Get();
    if (response.error.code != cpr::ErrorCode::OK || response.status_code != 200) return {};
    return body;
}

} // namespace core::llm
