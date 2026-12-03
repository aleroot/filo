#pragma once

#include "UsageResetView.hpp"
#include "core/llm/UsageResets.hpp"

#include <ftxui/component/event.hpp>

#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace tui {

/// Reads and spends the active account's usage-limit resets for the usage
/// popover. Requests run on detached workers that share only this object's
/// state, so closing Filo never waits for the network; the claim's
/// idempotency key makes an interrupted claim safe to repeat.
class UsageResetController {
public:
    struct Host {
        /// Requests a redraw; called from a worker thread.
        std::function<void()> wake_ui;
    };

    explicit UsageResetController(Host host);
    ~UsageResetController();

    UsageResetController(const UsageResetController&) = delete;
    UsageResetController& operator=(const UsageResetController&) = delete;

    /// The popover opened for @p account. Reads its resets unless a read of
    /// the same account is under a minute old; null @p resets hides the
    /// section.
    void open(std::shared_ptr<core::llm::IUsageResets> resets, std::string account);
    /// The popover closed: a pending confirmation and a shown outcome are
    /// dropped; a claim in flight keeps its outcome for the next look.
    void close();

    /// Keys and clicks of the resets section, true when consumed. `r` or
    /// Enter (or a click on the heading) discloses the list; ↑/↓ pick a
    /// reset; Enter or its "Use" button opens the confirmation dialog, which
    /// takes every event until answered: `y`, or Enter on "Use reset", spends
    /// it; `n`, Esc, or Enter on "Cancel" closes it; ←/→/Tab move the focus.
    bool handle_event(const ftxui::Event& event);

    [[nodiscard]] UsageResetView view() const;

    /// Where the last frame drew the section's buttons. UI thread only: the
    /// render writes it, handle_event reads it.
    [[nodiscard]] UsageResetHitboxes& hitboxes() noexcept { return hitboxes_; }

private:
    struct State;
    static void launch_read(const std::shared_ptr<State>& state);
    static void launch_redeem(const std::shared_ptr<State>& state);
    bool handle_ready(UsageResetView& view, const ftxui::Event& event);
    /// True when the user answered "Use reset".
    bool handle_confirming(UsageResetView& view, const ftxui::Event& event);

    UsageResetHitboxes hitboxes_;
    std::shared_ptr<State> state_;
};

} // namespace tui
