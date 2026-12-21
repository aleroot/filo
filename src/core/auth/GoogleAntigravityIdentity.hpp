#pragma once

/**
 * @file GoogleAntigravityIdentity.hpp
 * @brief Self-reported identity of the unofficial "Antigravity" client.
 *
 * Both the OAuth/control-plane layer (`core/auth`) and the streaming protocol
 * (`core/llm/protocols`) must present the exact same client identity: the
 * backend gates newer models on the `User-Agent` version and any divergence
 * between control-plane and streaming calls is a detection signal. The helpers
 * live here so neither layer depends on the other for them.
 *
 * Format captured from the real darwin/arm64 `antigravity/hub` client:
 * `antigravity/hub/<version> (aidev_client; os_type=darwin; arch=arm64; cl=1047352452)`.
 * The client is a Go binary that fills `os_type=%s` and `arch` at run time
 * (runtime.GOOS / GOARCH), so they report this host in Go's spelling — a
 * Linux/amd64 host claiming darwin/arm64 is a combination no genuine client
 * sends. `cl` is the changelist the 2.42.0 `language_server` was built from (the
 * binary's "changelist <cl> with baseline <n>" string, not the baseline);
 * it must be bumped together with `kAntigravityClientVersion`, because a
 * version/changelist pair the shipped client never produced is a fingerprint.
 *
 * Environment overrides (all optional):
 *   - `ANTIGRAVITY_CLI_VERSION` — reported client version.
 *   - `ANTIGRAVITY_USER_AGENT`  — full `User-Agent` replacement.
 */

#include "core/utils/HostTarget.hpp"

#include <cpr/cprtypes.h>

#include <cstdlib>
#include <format>
#include <string>
#include <string_view>

namespace core::auth::antigravity {

inline constexpr std::string_view kAntigravityEndpoint = "https://daily-cloudcode-pa.googleapis.com";
inline constexpr std::string_view kAntigravitySandboxEndpoint = "https://daily-cloudcode-pa.sandbox.googleapis.com";
inline constexpr std::string_view kAntigravityClientVersion = "2.42.0";
/// Build changelist of the `language_server` shipped with kAntigravityClientVersion.
inline constexpr std::string_view kAntigravityChangelist = "1047352452";

// The OAuth client identity the genuine `antigravity/hub` client presents at
// accounts.google.com — the `client_id` that appears as the `aud` of the
// id_token Google issues for an Antigravity sign-in, plus the secret of that
// *confidential* client (the token endpoint answers `client_secret is missing.`
// without it) — is deliberately NOT embedded here. GitHub secret scanning
// matches both halves, as "Google OAuth Client ID" and "Google OAuth Client
// Secret", and push protection rejects any commit carrying either, so a public
// repository cannot ship them. Both are configured per machine through
// `GOOGLE_ANTIGRAVITY_CLIENT_ID` / `_CLIENT_SECRET` or through
// `<config_dir>/antigravity.json`; see AntigravityClientCredentials.hpp.

/// Client version reported on the wire (`ANTIGRAVITY_CLI_VERSION` override, else the pinned release).
[[nodiscard]] inline std::string client_version() {
    if (const char* raw = std::getenv("ANTIGRAVITY_CLI_VERSION");
        raw && raw[0] != '\0') {
        return raw;
    }
    return std::string(kAntigravityClientVersion);
}

/// `User-Agent` identifying the Antigravity hub client (`ANTIGRAVITY_USER_AGENT` replaces the whole string).
[[nodiscard]] inline std::string user_agent() {
    if (const char* raw = std::getenv("ANTIGRAVITY_USER_AGENT");
        raw && raw[0] != '\0') {
        return raw;
    }
    constexpr auto host = core::utils::build_host_target();
    return std::format("antigravity/hub/{} (aidev_client; os_type={:go}; arch={:go}; cl={})",
                       client_version(), host.os, host.arch, kAntigravityChangelist);
}

/// A header value libcurl leaves off the wire: it skips a header with nothing
/// after the colon, and adds no `Accept: */*` of its own once one is named.
inline constexpr std::string_view kOmittedHeaderValue = " ";

/// Gives @p headers the transport headers of the hub's Go HTTP client, which
/// sends no `Accept` and offers only `Accept-Encoding: gzip`; libcurl would
/// otherwise add `Accept: */*` and offer every coding it knows. The offer
/// replaces libcurl's, which still decodes a gzip reply.
inline void apply_hub_transport_headers(cpr::Header& headers) {
    headers["Accept"] = std::string(kOmittedHeaderValue);
    headers["Accept-Encoding"] = "gzip";
}

/// Headers of a hub control-plane call (`loadCodeAssist`, quota reads, …).
[[nodiscard]] inline cpr::Header control_plane_headers(std::string_view authorization) {
    cpr::Header headers{{"Authorization", std::string(authorization)},
                        {"Content-Type", "application/json"},
                        {"User-Agent", user_agent()}};
    apply_hub_transport_headers(headers);
    return headers;
}

} // namespace core::auth::antigravity
