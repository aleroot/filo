#include "ResourceReader.hpp"
#include "PathDiagnostics.hpp"
#include "../ToolArgumentUtils.hpp"
#include "../ToolPolicy.hpp"
#include "../shell/ShellUtils.hpp"
#include "../../utils/ImageHeader.hpp"
#include "../../utils/JsonUtils.hpp"
#include <fstream>
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <format>
#include <system_error>

namespace core::tools::read {
std::expected<Batch, std::string> ResourceReader::read_all(
    const Options& options, const ToolInvocationContext& invocation) const {
    // A question needs the whole batch: an answer over part of the evidence
    // would read as if it had considered all of it. Anything else keeps the
    // readable part, so one bad entry neither costs every file nor hides
    // which entry was wrong.
    const bool all_or_nothing = options.paths.size() == 1 || !options.question.empty();
    Batch batch;
    for (const auto& path : options.paths) {
        auto source = read(path, options, invocation);
        if (source) {
            batch.sources.push_back(std::move(*source));
            batch.paths.push_back(path);
            continue;
        }
        if (all_or_nothing) return std::unexpected(source.error());
        // Workspace gates return a complete error envelope; keep its message.
        auto message = core::utils::json::first_string_field(source.error(), {"error"});
        batch.unread.push_back({.path = path, .error = message.value_or(source.error())});
    }
    if (batch.sources.empty()) {
        std::string message = "None of the " + std::to_string(batch.unread.size()) + " paths could be read.";
        for (const auto& entry : batch.unread) message += " " + entry.error;
        return std::unexpected(std::move(message));
    }
    return batch;
}
std::expected<Resource, std::string> ResourceReader::read(
    const std::string& path, const Options& options, const ToolInvocationContext& invocation) const {
    if (invocation.cancellation_requested && invocation.cancellation_requested())
        return std::unexpected("Read cancelled.");
    Resource resource{.uri = path};
    const bool http = path.starts_with("http://") || path.starts_with("https://");
    if (http) {
        if (auto error = policy::enforce_url_policy(names::kRead, path)) return std::unexpected(*error);
        // Both initial URL and redirects must clear read's policy as well as
        // the existing fetch policy. The transport receives the operation name.
        auto fetched = (web_ ? *web_ : web::WebAccess::instance()).fetch(
            {.url = path, .policy_tool = std::string(names::kRead), .preserve_bytes = true},
            invocation);
        if (!fetched) return std::unexpected(fetched.error());
        resource.uri = fetched->final_url;
        resource.kind = "web";
        resource.text = std::move(fetched->text);
        resource.truncated = fetched->truncated;
    } else if (path.starts_with("result://")) {
        if (invocation.session_context.session_id.empty())
            return std::unexpected("Stored results require a scoped session.");
        uint64_t offset = 0;
        do {
            auto chunk = store_.read(invocation.session_context.session_id, path.substr(9), offset);
            if (!chunk) return std::unexpected(chunk.error());
            const auto remaining = kMaxSourceBytes - resource.text.size();
            resource.text.append(chunk->content, 0, remaining);
            resource.truncated = !chunk->complete || chunk->content.size() > remaining;
            if (chunk->complete || resource.text.size() == kMaxSourceBytes) break;
            // A chunk that does not advance would otherwise spin forever on a
            // truncated or concurrently rewritten store entry.
            if (chunk->next_offset <= offset) {
                resource.truncated = true;
                break;
            }
            offset = chunk->next_offset;
        } while (true);
        resource.kind = "result";
    } else {
        if (path.contains("://")) return std::unexpected("Unsupported resource scheme. Available: local paths, HTTP(S), result://.");
        std::filesystem::path resolved;
        const auto& context = invocation.session_context;
        if (auto error = detail::check_workspace_access(path, path, context, &resolved, names::kRead))
            return std::unexpected(*error);
        resource.uri = resolved.string();
        std::error_code ec;
        const auto status = std::filesystem::status(resolved, ec);
        if (ec || status.type() == std::filesystem::file_type::not_found) {
            if (!ec || ec == std::errc::no_such_file_or_directory || ec == std::errc::not_a_directory
                || status.type() == std::filesystem::file_type::not_found) {
                return std::unexpected("Cannot read path '" + path + "': "
                                       + missing_path_reason(path, context) + ".");
            }
            return std::unexpected("Cannot read path '" + path + "': failed to inspect path ("
                                   + ec.message() + ").");
        }
        if (std::filesystem::is_directory(status)) {
            resource.kind = "directory";
            std::vector<std::string> entries;
            std::filesystem::directory_iterator iterator(resolved, ec), end;
            if (ec) return std::unexpected("Cannot list directory: " + ec.message());
            std::size_t visited = 0;
            for (; iterator != end; iterator.increment(ec)) {
                if (ec) return std::unexpected("Cannot complete directory listing: " + ec.message());
                if (++visited > 8192) { resource.truncated = true; break; }
                if (invocation.cancellation_requested && invocation.cancellation_requested())
                    return std::unexpected("Read cancelled.");
                const auto& entry = *iterator;
                std::error_code link_ec;
                const bool symlink = entry.is_symlink(link_ec);
                // A non-symlink child of an already-canonical directory cannot
                // escape the scope, so skip the per-entry realpath. Symlinks
                // still take the full check: their target might leave the workspace.
                const bool canonical_child = !link_ec && !symlink;
                if (detail::check_workspace_access(
                        entry.path(), entry.path().string(), context, nullptr, names::kRead,
                        canonical_child, canonical_child ? &entry : nullptr)) continue;
                std::error_code type_ec;
                const bool directory = entry.is_directory(type_ec);
                entries.push_back(entry.path().filename().string() + (directory ? "/\n" : "\n"));
            }
            if (ec) return std::unexpected("Cannot complete directory listing: " + ec.message());
            std::ranges::sort(entries);
            std::size_t listing_bytes = 0;
            for (const auto& entry : entries) listing_bytes += entry.size();
            resource.text.reserve(std::min(listing_bytes, kMaxSourceBytes));
            for (const auto& entry : entries) {
                if (resource.text.size() + entry.size() > kMaxSourceBytes) { resource.truncated = true; break; }
                resource.text += entry;
            }
        } else if (std::filesystem::is_regular_file(status)) {
            errno = 0;
            std::ifstream input(resolved, std::ios::binary);
            if (!input) {
                const int open_errno = errno;
                const std::string why = open_errno != 0
                    ? std::error_code(open_errno, std::generic_category()).message()
                    : std::string("unknown reason");
                return std::unexpected("Cannot open resource (" + why + ").");
            }
            // Size from the open descriptor so the allocation matches the bytes
            // this fd will actually yield; see read_text_file.
            input.seekg(0, std::ios::end);
            const std::streamoff end = input.tellg();
            input.seekg(0);
            if (end > 0) {
                const std::size_t request = static_cast<std::size_t>(
                    std::min<std::streamoff>(end, static_cast<std::streamoff>(kMaxSourceBytes) + 1));
                resource.text = read_prefix(input, request);
            } else if (end < 0) {
                resource.text = read_prefix(input, kMaxSourceBytes + 1);
            }
            if (input.bad()) return std::unexpected("Resource read failed.");
            resource.truncated = resource.text.size() > kMaxSourceBytes;
        } else return std::unexpected("Resource is not a regular file or directory.");
    }
    if (resource.text.size() > kMaxSourceBytes) {
        resource.text.resize(utf8_prefix_end(resource.text, kMaxSourceBytes));
        resource.truncated = true;
    }
    const std::string source_digest = digest(resource.text);
    const auto& resolved_uri = resource.uri;
    const auto ext = std::filesystem::path(http
        ? resolved_uri.substr(0, resolved_uri.find_first_of("?#")) : resolved_uri).extension().string();
    std::expected<Resource, std::string> decoded = std::move(resource);
    if (ext == ".ipynb" && decoded->kind != "directory") decoded = decode_notebook(std::move(*decoded), options);
    else if (!options.cell.empty())
        return std::unexpected("select.cell applies only to notebooks.");
    if (!decoded) return decoded;
    if (decoded->text.find('\0') != std::string::npos) {
        if (http && core::utils::image::sniff(decoded->text))
            return std::unexpected(std::format(
                "Image URL: images are attached only from local files. Download it with "
                "run_terminal_command, e.g. `curl -sL -o /tmp/filo-image '{}'`, then read /tmp/filo-image.",
                detail::shell_single_quote(resolved_uri)));
        if (decoded->kind == "text" && core::utils::image::sniff(decoded->text))
            return std::unexpected("Image file: read it on its own (a single path) to view it.");
        return std::unexpected("Binary resource has no supported text decoder.");
    }
    decoded->digest = source_digest;
    if (!options.expected_digest.empty() && options.expected_digest != decoded->digest)
        return std::unexpected("Resource changed since the referenced read. Read it again before using old locations.");
    return decoded;
}
} // namespace core::tools::read
