#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include "core/utils/JsonValue.hpp"

namespace core::config {

/// Read-only supplied configuration, with a separate private directory for
/// mutable state. The ordinary user configuration remains a fallback layer.
class ConfigSource {
public:
    using Documents = std::map<std::string, core::utils::JsonValue>;

    [[nodiscard]] static std::shared_ptr<const ConfigSource> open(
        const std::filesystem::path& input,
        const std::filesystem::path& fallback_directory);

    [[nodiscard]] const std::filesystem::path& input_path() const { return input_; }
    [[nodiscard]] const std::filesystem::path& state_directory() const { return state_; }
    [[nodiscard]] const std::filesystem::path& fallback_directory() const { return fallback_; }
    [[nodiscard]] const Documents& documents() const { return documents_; }
    [[nodiscard]] std::filesystem::path workspace_state_directory(const std::filesystem::path& workspace) const;

    /// Strict reads: absence is an omitted layer; malformed input is an error.
    [[nodiscard]] static std::optional<core::utils::JsonValue> read_document(
        const std::filesystem::path& path);

    [[nodiscard]] std::filesystem::path resolve_file(std::string_view name) const;
    /// Where the login `id` lives: this config's state when it supplies the
    /// login or signed in or out on its own, else the fallback store, used in
    /// place. Refresh tokens are single-use, so an inherited login is never
    /// copied: its refreshes rotate the fallback's token. Sign-ins go where
    /// login_directory says; a logout stays in this config's state. Opening
    /// the config folds any state copy of a login another store holds (the
    /// fallback, or another config's state with the same refresh token) back
    /// into that store, and this config then reads it there.
    [[nodiscard]] std::filesystem::path credential_directory(std::string_view id) const;
    /// Called when the provider rejected the refresh token of the login `id`
    /// resolves to. Another store (the fallback or another config's state)
    /// may hold a live login to the same account: typically the copy this
    /// one was exported from, which refreshed first and so retired this
    /// refresh token. This config then reads that store instead, and true is
    /// returned; false when there is none and only a sign-in can help.
    /// `rejected_refresh_fingerprint` (refresh_token_fingerprint of the
    /// rejected token) tells it from a login written since, which is kept
    /// and also answers true: the retry reads it.
    [[nodiscard]] bool adopt_live_login(std::string_view id,
                                        std::string_view rejected_refresh_fingerprint = {}) const;
    /// Where a new sign-in for `id` is written: the fallback, unless this
    /// config supplies that login or signed in or out of it on its own. So a
    /// sign-in to a provider the config does not carry repairs the default
    /// configuration too, instead of hiding a second login here.
    [[nodiscard]] std::filesystem::path login_directory(std::string_view id) const;
    void claim_credential(std::string_view id) const;
    void verify_available() const;

private:
    ConfigSource(std::filesystem::path input, std::filesystem::path state,
                 std::filesystem::path fallback, Documents documents,
                 std::vector<std::string> credential_files);
    [[nodiscard]] bool owns_credential(std::string_view id) const;
    std::filesystem::path input_, state_, fallback_;
    Documents documents_;
    std::vector<std::string> credential_files_;
    bool directory_input_;
};

} // namespace core::config
