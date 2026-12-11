#include "UsageResetController.hpp"

#include "core/utils/DetachedWorkTracker.hpp"
#include "core/utils/Uuid.hpp"

#include <ftxui/component/mouse.hpp>

#include <algorithm>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>

namespace tui {

using core::llm::IUsageResets;
using core::llm::UsageResetOffer;
using core::llm::UsageResetOutcome;
using core::llm::UsageResetResult;
using Phase = UsageResetView::Phase;

namespace {
// Claude's usage endpoint rate-limits aggressively; reopening the popover
// within this window shows the last answer.
constexpr auto kReadFreshness = std::chrono::minutes(1);

bool is_key(const ftxui::Event& event, char lower) {
    return event == ftxui::Event::Character(lower)
        || event == ftxui::Event::Character(static_cast<char>(lower - 'a' + 'A'));
}

/// A left click inside @p box.
bool clicked(const ftxui::Event& event, const ftxui::Box& box) {
    if (!event.is_mouse()) return false;
    const auto mouse = ftxui::Event(event).mouse(); // Event::mouse() is not const.
    return mouse.button == ftxui::Mouse::Left && mouse.motion == ftxui::Mouse::Pressed
        && box.Contain(mouse.x, mouse.y);
}
} // namespace

UsageResetTotals usage_reset_totals(const std::vector<UsageResetOffer>& offers) {
    UsageResetTotals totals;
    for (const auto& offer : offers) {
        totals.held += offer.count;
        if (offer.claimable) totals.claimable += offer.count;
        if (offer.expires_at > 0
            && (totals.next_expiry == 0 || offer.expires_at < totals.next_expiry)) {
            totals.next_expiry = offer.expires_at;
        }
    }
    return totals;
}

struct UsageResetController::State {
    std::mutex wake_mutex;
    std::function<void()> wake; // Cleared when the controller goes away.

    std::mutex mutex;
    std::shared_ptr<IUsageResets> resets;
    std::string account;
    UsageResetView view;
    bool busy = false;           // A worker is running.
    bool read_pending = false;   // The account changed while a worker ran.
    bool redeem_waiting = false; // Confirmed while a read ran; sent when it ends.
    std::chrono::steady_clock::time_point read_at{};
    // Claims that failed without the provider settling them, per account.
    // A retry resends the same reset under the same idempotency key, so a
    // claim that went through unseen answers "already done" instead of
    // spending a second reset; it outlives an account switch and a re-read.
    struct Claim {
        UsageResetOffer offer;
        std::string request_id;
    };
    std::unordered_map<std::string, Claim> unanswered;

    /// The claim a confirmation sends: the account's unanswered one, else a
    /// new claim of the reset the dialog showed.
    Claim& claim_to_send() {
        if (auto it = unanswered.find(account); it != unanswered.end()) return it->second;
        return unanswered[account] = {view.pending, core::utils::random_uuid_v4()};
    }

    void publish_retry() {
        const auto it = unanswered.find(account);
        view.retry_pending = it != unanswered.end();
        view.retry_label = view.retry_pending ? it->second.offer.label : std::string{};
    }

    /// Opens the dialog for @p offer, or for the unanswered claim's reset.
    void ask(const UsageResetOffer& offer) {
        const auto it = unanswered.find(account);
        view.pending = it != unanswered.end() ? it->second.offer : offer;
        view.phase = Phase::Confirming;
        view.confirm_focused = false;
        view.outcome.reset();
    }

    /// Settles `phase` once no worker is reading: the list when there is
    /// something to show, else nothing. A dialog or a claim keeps its phase.
    void settle_phase() {
        view.refreshing = false;
        if (!view.offers.empty()) {
            view.selected = std::min(view.selected, view.offers.size() - 1);
        }
        if (view.phase == Phase::Confirming || view.phase == Phase::Redeeming) return;
        view.phase = !view.offers.empty() || view.outcome || view.retry_pending
            ? Phase::Ready : Phase::Hidden;
    }

    void notify() {
        std::lock_guard lock(wake_mutex);
        if (wake) wake();
    }
};

UsageResetController::UsageResetController(Host host)
    : state_(std::make_shared<State>()) {
    state_->wake = std::move(host.wake_ui);
}

UsageResetController::~UsageResetController() {
    std::lock_guard lock(state_->wake_mutex);
    state_->wake = {};
}

void UsageResetController::open(std::shared_ptr<IUsageResets> resets, std::string account) {
    {
        std::lock_guard lock(state_->mutex);
        if (state_->view.phase == Phase::Confirming) state_->view.phase = Phase::Ready;
        const bool same = resets && account == state_->account && state_->resets;
        if (same && state_->busy) return;
        // The provider hands out a fresh service each time; keep the newest,
        // so a changed endpoint or credential source is used from now on.
        if (same) state_->resets = std::move(resets);
        if (same && std::chrono::steady_clock::now() - state_->read_at < kReadFreshness) return;
        if (!same) {
            state_->resets = std::move(resets);
            state_->account = std::move(account);
            state_->view = {};
            state_->redeem_waiting = false;
            state_->publish_retry();
        }
        if (!state_->resets) return;
        if (state_->busy) {
            state_->read_pending = true;
            return;
        }
    }
    launch_read(state_);
}

void UsageResetController::close() {
    hitboxes_ = {};
    std::lock_guard lock(state_->mutex);
    if (state_->view.phase == Phase::Redeeming) return;
    if (state_->view.phase == Phase::Confirming) state_->view.phase = Phase::Ready;
    state_->view.outcome.reset();
    if (state_->view.offers.empty() && !state_->view.retry_pending) {
        state_->view.phase = Phase::Hidden;
    }
}

bool UsageResetController::handle_event(const ftxui::Event& event) {
    {
        std::lock_guard lock(state_->mutex);
        auto& view = state_->view;
        if (view.phase == Phase::Ready) return handle_ready(view, event);
        if (view.phase != Phase::Confirming) return false;
        if (!handle_confirming(view, event)) return true; // The dialog takes every event.
        view.phase = Phase::Redeeming;
    }
    launch_redeem(state_);
    return true;
}

bool UsageResetController::handle_ready(UsageResetView& view, const ftxui::Event& event) {
    if (view.offers.empty() && !view.retry_pending) return false;
    const auto ask_selected = [&] {
        if (view.retry_pending) {
            state_->ask({});
        } else if (view.selected < view.offers.size() && view.offers[view.selected].claimable) {
            state_->ask(view.offers[view.selected]);
        }
        return true;
    };

    if (event.is_mouse()) {
        if (clicked(event, hitboxes_.heading)) {
            view.expanded = !view.expanded;
            return true;
        }
        if (view.retry_pending && clicked(event, hitboxes_.retry)) return ask_selected();
        for (std::size_t i = 0; i < view.offers.size(); ++i) {
            const bool on_use = i < hitboxes_.use.size() && clicked(event, hitboxes_.use[i]);
            const bool on_row = i < hitboxes_.rows.size() && clicked(event, hitboxes_.rows[i]);
            if (!on_use && !on_row) continue;
            view.selected = i;
            return on_use && !view.retry_pending ? ask_selected() : true;
        }
        return false;
    }
    if (is_key(event, 'r')) {
        view.expanded = !view.expanded;
        return true;
    }
    if (event == ftxui::Event::Return) {
        if (view.retry_pending || view.expanded) return ask_selected();
        view.expanded = true;
        return true;
    }
    if (!view.expanded || view.offers.empty()) return false;
    if (event == ftxui::Event::ArrowUp) {
        if (view.selected > 0) --view.selected;
        return true;
    }
    if (event == ftxui::Event::ArrowDown) {
        if (view.selected + 1 < view.offers.size()) ++view.selected;
        return true;
    }
    return false;
}

bool UsageResetController::handle_confirming(UsageResetView& view, const ftxui::Event& event) {
    if (clicked(event, hitboxes_.confirm) || is_key(event, 'y')
        || (event == ftxui::Event::Return && view.confirm_focused)) {
        return true;
    }
    if (clicked(event, hitboxes_.cancel) || is_key(event, 'n') || event == ftxui::Event::Escape
        || event == ftxui::Event::Return) {
        view.phase = Phase::Ready;
        return false;
    }
    if (event == ftxui::Event::ArrowLeft || event == ftxui::Event::ArrowRight
        || event == ftxui::Event::Tab || event == ftxui::Event::TabReverse) {
        view.confirm_focused = !view.confirm_focused;
    }
    return false;
}

UsageResetView UsageResetController::view() const {
    std::lock_guard lock(state_->mutex);
    return state_->view;
}

void UsageResetController::launch_read(const std::shared_ptr<State>& state) {
    std::shared_ptr<IUsageResets> resets;
    {
        std::lock_guard lock(state->mutex);
        if (state->busy || !state->resets) return;
        state->busy = true;
        state->read_pending = false;
        resets = state->resets;
        if (state->view.offers.empty()) {
            if (state->view.phase == Phase::Hidden) state->view.phase = Phase::Loading;
        } else {
            state->view.refreshing = true;
        }
    }
    std::thread(core::utils::DetachedWorkTracker::track([state, resets = std::move(resets)] {
        std::vector<UsageResetOffer> offers;
        bool threw = false;
        try {
            offers = resets->read();
        } catch (...) {
            // A failed read (expired sign-in) hides the section until the
            // next look, which tries again.
            threw = true;
        }
        bool again = false;
        bool redeem = false;
        {
            std::lock_guard lock(state->mutex);
            state->busy = false;
            again = state->read_pending;
            if (!again && state->resets == resets) {
                state->read_at = threw ? std::chrono::steady_clock::time_point{}
                                       : std::chrono::steady_clock::now();
                std::erase_if(offers, [](const auto& offer) { return offer.count <= 0; });
                state->view.offers = std::move(offers);
                state->settle_phase();
                redeem = state->redeem_waiting;
            }
        }
        if (again) {
            launch_read(state);
        } else if (redeem) {
            launch_redeem(state);
        }
        state->notify();
    })).detach();
}

void UsageResetController::launch_redeem(const std::shared_ptr<State>& state) {
    std::shared_ptr<IUsageResets> resets;
    std::string account;
    State::Claim claim;
    {
        std::lock_guard lock(state->mutex);
        if (!state->resets || state->view.phase != Phase::Redeeming) return;
        // A read is refreshing the count; the claim goes out when it ends.
        if (state->busy) {
            state->redeem_waiting = true;
            return;
        }
        state->busy = true;
        state->redeem_waiting = false;
        resets = state->resets;
        account = state->account;
        claim = state->claim_to_send();
        state->publish_retry();
    }
    state->notify();
    std::thread(core::utils::DetachedWorkTracker::track(
        [state, resets = std::move(resets), account = std::move(account),
         claim = std::move(claim)] {
        UsageResetOutcome outcome;
        try {
            outcome = resets->redeem(claim.offer, claim.request_id);
        } catch (const std::exception& error) {
            outcome.detail = error.what();
        } catch (...) {
            outcome.detail = "unexpected error";
        }
        {
            std::lock_guard lock(state->mutex);
            state->busy = false;
            // Any answer settles the claim; only one that got none is retried.
            if (outcome.result != UsageResetResult::Failed) state->unanswered.erase(account);
            // The popover may have moved to another account meanwhile; its
            // read is pending and the outcome is not its own.
            if (state->resets == resets) {
                state->view.phase = Phase::Ready;
                state->view.outcome = outcome;
            }
            state->publish_retry();
        }
        // Read again whatever the answer: a claim whose answer was lost may
        // still have gone through, and the count shows it.
        launch_read(state);
        state->notify();
    })).detach();
}

} // namespace tui
