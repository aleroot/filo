#include "UsageResetController.hpp"

#include "core/utils/Uuid.hpp"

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
} // namespace

struct UsageResetController::State {
    std::mutex wake_mutex;
    std::function<void()> wake; // Cleared when the controller goes away.

    std::mutex mutex;
    std::shared_ptr<IUsageResets> resets;
    std::string account;
    UsageResetView view;
    bool busy = false;         // A worker is running.
    bool read_pending = false; // The account changed while a worker ran.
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

    /// The claim the next confirmation sends: the account's unanswered one,
    /// else a new claim of the offered reset.
    Claim& claim_to_send() {
        if (auto it = unanswered.find(account); it != unanswered.end()) return it->second;
        return unanswered[account] = {*view.offer, core::utils::random_uuid_v4()};
    }

    void publish_retry() { view.retry_pending = unanswered.contains(account); }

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
    std::lock_guard lock(state_->mutex);
    if (state_->view.phase == Phase::Redeeming) return;
    if (state_->view.phase == Phase::Confirming) state_->view.phase = Phase::Ready;
    state_->view.outcome.reset();
    if (!state_->view.offer && !state_->view.retry_pending) state_->view.phase = Phase::Hidden;
}

bool UsageResetController::handle_event(const ftxui::Event& event) {
    {
        std::lock_guard lock(state_->mutex);
        auto& view = state_->view;
        if (view.phase == Phase::Ready
            && (event == ftxui::Event::Character('r') || event == ftxui::Event::Character('R'))) {
            if (!view.retry_pending && (!view.offer || view.offer->usable_now <= 0)) return false;
            // The count is being refreshed; the answer is moments away.
            if (state_->busy) return true;
            view.phase = Phase::Confirming;
            view.outcome.reset();
            return true;
        }
        if (view.phase != Phase::Confirming) return false;
        if (event == ftxui::Event::Character('n') || event == ftxui::Event::Character('N')
            || event == ftxui::Event::Escape) {
            view.phase = Phase::Ready;
            return true;
        }
        if (!(event == ftxui::Event::Character('y') || event == ftxui::Event::Character('Y')
              || event == ftxui::Event::Return)) {
            return false;
        }
    }
    start_redeem();
    return true;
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
        if (!state->view.offer) state->view.phase = Phase::Loading;
    }
    std::thread([state, resets = std::move(resets)] {
        std::optional<UsageResetOffer> offer;
        bool threw = false;
        try {
            offer = resets->read();
        } catch (...) {
            // A failed read (expired sign-in) hides the section until the
            // next look, which tries again.
            threw = true;
        }
        bool again = false;
        {
            std::lock_guard lock(state->mutex);
            state->busy = false;
            again = state->read_pending;
            if (!again && state->resets == resets) {
                state->read_at = threw ? std::chrono::steady_clock::time_point{}
                                       : std::chrono::steady_clock::now();
                state->view.offer = std::move(offer);
                state->view.phase =
                    state->view.offer || state->view.outcome || state->view.retry_pending
                    ? Phase::Ready : Phase::Hidden;
            }
        }
        if (again) launch_read(state);
        state->notify();
    }).detach();
}

void UsageResetController::start_redeem() {
    std::shared_ptr<IUsageResets> resets;
    std::string account;
    State::Claim claim;
    {
        std::lock_guard lock(state_->mutex);
        if (state_->busy || !state_->resets || state_->view.phase != Phase::Confirming
            || (!state_->view.offer && !state_->view.retry_pending)) {
            return;
        }
        state_->busy = true;
        state_->view.phase = Phase::Redeeming;
        resets = state_->resets;
        account = state_->account;
        claim = state_->claim_to_send();
        state_->publish_retry();
    }
    state_->notify();
    std::thread([state = state_, resets = std::move(resets), account = std::move(account),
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
    }).detach();
}

} // namespace tui
