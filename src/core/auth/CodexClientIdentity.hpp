#pragma once

#include <string>
#include <string_view>

namespace core::auth::codex_cli {

// Identity the ChatGPT subscription backend expects from the official Codex
// CLI. The backend gates models on the reported version ("requires a newer
// version of Codex"), so both the `version` header and the catalog query use
// the released CLI version rather than Filo's own.
//
// Audited against openai/codex (codex-rs) main ef5c017 (2026-12-13); the
// latest stable release is rust-v0.177.4. The first catalog that lists
// gpt-6.3-astra was 0.177.2 (minimal client 0.177.0). The first stable catalog that
// lists gpt-6.2-sol and gpt-6.2-astra was 0.170.0 (minimal client 0.166.0). The originator and
// User-Agent shape are unchanged (login/src/auth/default_client.rs). The
// version is stamped at release time and is not in the source tree, so it is
// taken from the release tag.
inline constexpr std::string_view kOriginator = "codex_cli_rs";
inline constexpr std::string_view kClientVersion = "0.177.4";

[[nodiscard]] const std::string& originator();
[[nodiscard]] const std::string& client_version();
[[nodiscard]] const std::string& user_agent();

} // namespace core::auth::codex_cli
