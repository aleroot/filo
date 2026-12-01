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

    /// An offer's key (`r`, or `1`..`9` when there are several kinds) asks
    /// to spend one, then `y`/Enter confirms and `n`/Esc cancels.
    /// True when the event was consumed.
    bool handle_event(const ftxui::Event& event);

    [[nodiscard]] UsageResetView view() const;

private:
    struct State;
    static void launch_read(const std::shared_ptr<State>& state);
    void start_redeem();

    std::shared_ptr<State> state_;
};

} // namespace tui
