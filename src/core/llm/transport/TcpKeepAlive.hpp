#pragma once

#include <curl/curl.h>

namespace core::llm::transport {

// A reasoning stream can be quiet for minutes. Probe the TCP peer without
// moving the application idle deadline. Older curl leaves the count to the OS.
inline void enable_tcp_keepalive(CURL* handle) noexcept {
    curl_easy_setopt(handle, CURLOPT_TCP_KEEPALIVE, 1L);
    curl_easy_setopt(handle, CURLOPT_TCP_KEEPIDLE, 30L);
    curl_easy_setopt(handle, CURLOPT_TCP_KEEPINTVL, 10L);
#if LIBCURL_VERSION_NUM >= 0x080900
    curl_easy_setopt(handle, CURLOPT_TCP_KEEPCNT, 3L);
#endif
}

} // namespace core::llm::transport
