#pragma once

#include "core/llm/ModelCatalogDiscovery.hpp"

#include <span>
#include <string>

namespace tui {

/// How fresh the model list a picker page shows is, aggregated over the
/// endpoint sources behind the page. Rendered as a small chip beside the
/// page's purpose line: a spinner while a fetch is in flight, a red cross
/// when the last fetch failed, an amber warning when the list is not what
/// the endpoint promised, and a quiet mark when the list is live or built-in.
struct ModelCatalogStatus {
    /// A catalog fetch is in flight; the page may still change.
    bool refreshing = false;
    /// The last fetch of at least one source failed.
    bool failed = false;
    /// Failed, but models fetched earlier are still on the page.
    bool stale = false;
    /// The list holds something the user should notice (see note).
    bool warning = false;
    /// At least one source's last fetch succeeded.
    bool live = false;
    /// No source fetches a live catalog; the list is the built-in registry.
    bool registry_only = false;
    /// Short detail: the fetch error, or what the warning is about.
    std::string note;

    [[nodiscard]] bool empty() const noexcept {
        return !refreshing && !failed && !warning && !live && !registry_only;
    }
};

/// Aggregates per-source catalog snapshots into one page status. A fetch in
/// flight outranks a failure, which outranks success; `registry_only` holds
/// only when no source ever attempts a fetch. On failure `note` carries the
/// first error, shortened to one line.
[[nodiscard]] ModelCatalogStatus summarize_model_catalogs(
    std::span<const core::llm::ProviderModelCatalogSnapshot> snapshots);

} // namespace tui