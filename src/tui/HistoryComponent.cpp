#include "HistoryComponent.hpp"

#include "MarkdownRenderer.hpp"
#include "TuiTheme.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>

namespace tui {
namespace {

constexpr int kWheelScrollLines = 3;
constexpr int kArrowScrollLines = 2;
constexpr int kPageScrollLines = 18;
constexpr int kBottomThresholdLines = 3;

} // namespace

bool UserMessageClickTracker::edit_press(std::string_view key,
                                         const ftxui::Mouse& mouse,
                                         Clock::time_point now) {
    // An Option-click says it outright, like the tab's rename gesture.
    if (mouse.meta) {
        last_press_.reset();
        return true;
    }
    if (last_press_ && last_press_->key == key
        && now - last_press_->at <= kDoubleClickWindow
        && std::abs(mouse.x - last_press_->x) <= 1 && mouse.y == last_press_->y) {
        last_press_.reset();
        return true;
    }
    last_press_ = Press{.key = std::string(key), .x = mouse.x, .y = mouse.y, .at = now};
    return false;
}

HistoryComponent::HistoryComponent(
    std::function<std::vector<UiMessage>()> get_messages,
    const std::atomic<size_t>& animation_tick,
    std::function<ConversationRenderOptions()> get_options)
    : HistoryComponent(
          [get_messages = std::move(get_messages)]() {
              return std::make_shared<const std::vector<UiMessage>>(get_messages());
          },
          animation_tick,
          std::move(get_options)) {}

HistoryComponent::HistoryComponent(
    std::function<MessageSnapshot()> get_messages,
    const std::atomic<size_t>& animation_tick,
    std::function<ConversationRenderOptions()> get_options)
    : get_messages_(std::move(get_messages)),
      animation_tick_(animation_tick),
      get_options_(std::move(get_options)) {}

ftxui::Element HistoryComponent::OnRender() {
    if (scroll_anchor_->follow_bottom && scroll_intent_ == ScrollIntent::UserHeld) {
        // The last frame reached the bottom after a disclosure closed.
        SetScrollIntent(ScrollIntent::FollowBottom);
    }

    const auto snapshot = get_messages_();
    auto options = get_options_();
    options.system_disclosure_expanded = &disclosure_expanded_;

    const auto sync = transcript_viewport_.Sync(
        snapshot,
        compute_render_cache_key(options));

    if (sync.current_count < sync.previous_count) {
        // The transcript was cleared or replaced; any prior user-held scroll
        // position belongs to the old content. A card asked to be revealed
        // in the new one keeps its request.
        if (!scroll_anchor_->placement) ResetToBottom();
    } else if (sync.current_count > sync.previous_count) {
        // A new message card was added (user turn, tool card, assistant card, …).
        if (scroll_intent_ == ScrollIntent::FollowBottom) {
            scroll_anchor_->follow_bottom = true;  // keep pinned to the bottom
        } else {
            new_content_while_held_ = true;         // do not yank; show indicator
        }
    }

    // A streamed update can change an existing card without adding a message.
    // Surface it to a reader, but leave the anchor untouched: the scroll
    // decorator keeps the same FTXUI line in view.
    if (sync.content_changed && scroll_intent_ == ScrollIntent::UserHeld) {
        new_content_while_held_ = true;
    }

    const std::size_t tick = animation_tick_.load(std::memory_order_relaxed);
    options.animation_tick = &animation_tick_;
    auto panel = transcript_viewport_.Render(
        tick, options, scroll_anchor_, &disclosure_hitboxes_);

    // Overlay a "\u2193 new content" badge when new content arrived while the
    // user was scrolled up. It disappears as soon as they return to the bottom.
    if (!new_content_while_held_) {
        return panel;
    }

    auto badge = ftxui::text(" \u2193 new content ")
        | ftxui::bold
        | ftxui::color(ftxui::Color::Black)
        | ftxui::bgcolor(tui::FillYellowBright);

    return ftxui::dbox({
        std::move(panel),
        ftxui::vbox({
            ftxui::filler(),
            ftxui::hbox({ftxui::filler(), std::move(badge)})
        })
    });
}

bool HistoryComponent::Focusable() const {
    return true;
}

bool HistoryComponent::OnEvent(ftxui::Event event) {
    if (event.is_mouse()) {
        transcript_viewport_.TrackSelection(event.mouse());
        // What is drawn over this cell answers for it, not the transcript.
        if (pointer_covered_ && pointer_covered_(event.mouse().x, event.mouse().y)) {
            return false;
        }
        return OnMouseEvent(event);
    }

    if (Focused()) {
        if (event == ftxui::Event::ArrowUp) {
            ScrollByLines(-kArrowScrollLines);
            return true;
        }
        if (event == ftxui::Event::ArrowDown) {
            ScrollByLines(kArrowScrollLines);
            return true;
        }
        if (event == ftxui::Event::PageUp) {
            ScrollByLines(-kPageScrollLines);
            return true;
        }
        if (event == ftxui::Event::PageDown) {
            ScrollByLines(kPageScrollLines);
            return true;
        }
        if (event == ftxui::Event::Home) {
            scroll_anchor_->focus_y = 0;
            SetScrollIntent(ScrollIntent::UserHeld);
            return true;
        }
        if (event == ftxui::Event::End) {
            scroll_anchor_->focus_y = scroll_anchor_->content_height;
            SetScrollIntent(ScrollIntent::FollowBottom);
            return true;
        }
        // Escape or Enter returns focus to the input.
        if (event == ftxui::Event::Escape || event == ftxui::Event::Return) {
            return false;
        }
    }
    return false;
}

void HistoryComponent::ScrollUp(float amount) {
    const int lines = std::max(1, static_cast<int>(std::ceil(
        amount * static_cast<float>(std::max(scroll_anchor_->content_height, 1)))));
    ScrollByLines(-lines);
}

void HistoryComponent::ScrollDown(float amount) {
    const int lines = std::max(1, static_cast<int>(std::ceil(
        amount * static_cast<float>(std::max(scroll_anchor_->content_height, 1)))));
    ScrollByLines(lines);
}

void HistoryComponent::ScrollPageUp() {
    ScrollByLines(-kPageScrollLines);
}

void HistoryComponent::ScrollPageDown() {
    ScrollByLines(kPageScrollLines);
}

void HistoryComponent::JumpToMessage(std::size_t message_index, std::size_t message_count) {
    if (message_count <= 1) {
        scroll_anchor_->focus_y = scroll_anchor_->content_height;
        SetScrollIntent(ScrollIntent::FollowBottom);
        return;
    }
    const float ratio = static_cast<float>(message_index)
        / static_cast<float>(message_count - 1);
    scroll_anchor_->focus_y = static_cast<int>(std::lround(
        std::clamp(ratio, 0.0f, 1.0f)
        * static_cast<float>(scroll_anchor_->content_height)));
    // Navigating to the last message resumes auto-follow; anything else is a
    // deliberate user jump that suspends it.
    SetScrollIntent(IsNearBottom() ? ScrollIntent::FollowBottom
                                   : ScrollIntent::UserHeld);
}

// ── Scroll-intent state machine ───────────────────────────────────────────

void HistoryComponent::RevealMessage(std::string message_id) {
    SetScrollIntent(ScrollIntent::UserHeld);
    scroll_anchor_->placement = {.message_id = std::move(message_id)};
}

void HistoryComponent::ResetToBottom() {
    scroll_anchor_->focus_y = scroll_anchor_->content_height;
    SetScrollIntent(ScrollIntent::FollowBottom);
}

bool HistoryComponent::IsAutoScrollFollowing() const noexcept {
    return scroll_intent_ == ScrollIntent::FollowBottom;
}

bool HistoryComponent::HasNewContentIndicator() const noexcept {
    return new_content_while_held_;
}

float HistoryComponent::ScrollPosition() const noexcept {
    if (scroll_intent_ == ScrollIntent::FollowBottom) {
        return 1.0f;
    }
    return static_cast<float>(CurrentFocusY())
        / static_cast<float>(std::max(scroll_anchor_->content_height, 1));
}

std::size_t HistoryComponent::CacheBuildCount() const noexcept {
    return transcript_viewport_.CacheBuildCount();
}

std::size_t HistoryComponent::ViewportBuildCount() const noexcept {
    return transcript_viewport_.ViewportBuildCount();
}

std::size_t HistoryComponent::MessageMeasureCount() const noexcept {
    return transcript_viewport_.MessageMeasureCount();
}

std::size_t HistoryComponent::CardBuildCount() const noexcept {
    return transcript_viewport_.CardBuildCount();
}

void HistoryComponent::SetScrollIntent(ScrollIntent intent) {
    scroll_intent_ = intent;
    scroll_anchor_->follow_bottom = intent == ScrollIntent::FollowBottom;
    // Any scroll replaces a card still waiting to be put in its place.
    scroll_anchor_->placement.reset();
    scroll_anchor_->follow_if_at_bottom = false;
    // Returning to FollowBottom clears the indicator badge — the user
    // has scrolled back down and will see the new content naturally.
    if (intent == ScrollIntent::FollowBottom) {
        new_content_while_held_ = false;
    }
}

bool HistoryComponent::IsNearBottom() const noexcept {
    return CurrentFocusY()
        >= std::max(0, scroll_anchor_->content_height - kBottomThresholdLines);
}

int HistoryComponent::CurrentFocusY() const noexcept {
    return std::clamp(scroll_anchor_->focus_y, 0, scroll_anchor_->content_height);
}

void HistoryComponent::ScrollByLines(int lines) {
    const int content_height = std::max(scroll_anchor_->content_height, 1);
    scroll_anchor_->focus_y = std::clamp(CurrentFocusY() + lines, 0, content_height);
    if (lines < 0) {
        SetScrollIntent(ScrollIntent::UserHeld);
    } else if (IsNearBottom()) {
        SetScrollIntent(ScrollIntent::FollowBottom);
    } else {
        SetScrollIntent(ScrollIntent::UserHeld);
    }
}

bool HistoryComponent::HandleWheel(ftxui::Event event) {
    // Single source of truth for mouse-wheel scrolling.
    //
    // Direction follows the universal terminal convention: WheelUp moves toward
    // the top of the transcript, WheelDown toward the bottom. The terminal
    // emulator is responsible for mapping the user's physical gesture —
    // including the macOS "natural scrolling" preference — onto these two
    // button codes, so no OS-specific inversion belongs here. (Verified against
    // FTXUI's Frame layout: raising focus_y scrolls the viewport toward later
    // content, so WheelDown → focus_y↑ is correct.)
    if (!event.is_mouse()) {
        return false;
    }
    if (event.mouse().button == ftxui::Mouse::WheelUp) {
        ScrollByLines(-kWheelScrollLines);
        return true;
    }
    if (event.mouse().button == ftxui::Mouse::WheelDown) {
        ScrollByLines(kWheelScrollLines);
        return true;
    }
    return false;
}

void HistoryComponent::ExpandDisclosures(const std::vector<std::string>& keys) {
    for (const auto& key : keys) {
        disclosure_expanded_[key] = true;
    }
}

void HistoryComponent::SetFileChangeActionOpener(std::function<void(std::string_view key)> opener) {
    file_change_action_opener_ = std::move(opener);
}

void HistoryComponent::SetLinkOpener(std::function<void(std::string_view href)> opener) {
    link_opener_ = std::move(opener);
}

void HistoryComponent::SetUserMessageEditOpener(std::function<void(std::string_view key)> opener) {
    user_message_edit_opener_ = std::move(opener);
}

void HistoryComponent::SetPointerCover(std::function<bool(int x, int y)> covered) {
    pointer_covered_ = std::move(covered);
}

std::optional<std::string> HistoryComponent::LinkAt(int x, int y) const {
    for (const auto& [key, box] : disclosure_hitboxes_) {
        if (!box.Contain(x, y)) continue;
        if (auto link = parse_markdown_link_key(key)) return std::move(link->href);
    }
    return std::nullopt;
}

bool HistoryComponent::OnMouseEvent(ftxui::Event event) {
    // A link opens when the button is released where it was pressed. The
    // press is left to FTXUI, so a drag that starts on a link, even one that
    // ends on it, still selects text.
    if (link_opener_ && event.mouse().button == ftxui::Mouse::Left) {
        const int x = event.mouse().x;
        const int y = event.mouse().y;
        if (event.mouse().motion == ftxui::Mouse::Pressed) {
            pressed_link_ = LinkAt(x, y);
            pressed_x_ = x;
            pressed_y_ = y;
            if (pressed_link_) return false;
        } else if (event.mouse().motion == ftxui::Mouse::Moved
                   && (x != pressed_x_ || y != pressed_y_)) {
            pressed_link_.reset();
        } else if (event.mouse().motion == ftxui::Mouse::Released && pressed_link_) {
            const auto pressed = std::exchange(pressed_link_, std::nullopt);
            if (x == pressed_x_ && y == pressed_y_ && LinkAt(x, y) == pressed) {
                link_opener_(*pressed);
                return true;
            }
            return false;
        }
    }

    // A user prompt's bubble answers the edit gesture: a double-click or an
    // Option-click, the transcript's counterpart of the tab rename. The first
    // press is left to FTXUI so a selection can still start; only the second
    // press (or the Option-click) is claimed.
    if (user_message_edit_opener_ && event.mouse().button == ftxui::Mouse::Left) {
        const auto& mouse = event.mouse();
        if (mouse.motion == ftxui::Mouse::Moved) {
            user_message_clicks_.drag();
        } else if (mouse.motion == ftxui::Mouse::Pressed) {
            std::string_view target;
            for (const auto& [key, box] : disclosure_hitboxes_) {
                if (is_user_message_key(key) && box.Contain(mouse.x, mouse.y)) {
                    target = key;
                    break;
                }
            }
            if (target.empty()) {
                user_message_clicks_.forget();
            } else if (user_message_clicks_.edit_press(
                           target, mouse, std::chrono::steady_clock::now())) {
                user_message_edit_opener_(target);
                return true;
            }
        }
    }

    if (event.mouse().button == ftxui::Mouse::Left
        && event.mouse().motion == ftxui::Mouse::Pressed) {
        // A file row's affordances are tested first: the row's own
        // disclosure box covers the whole line, these cells included, so the
        // narrower targets have to win.
        if (file_change_action_opener_) {
            for (const auto& [key, box] : disclosure_hitboxes_) {
                if (is_turn_file_change_open_key(key)
                    && box.Contain(event.mouse().x, event.mouse().y)) {
                    file_change_action_opener_(key);
                    return true;
                }
            }
        }

        // Clicking a system-message disclosure chevron toggles its details.
        for (const auto& [disclosure_id, box] : disclosure_hitboxes_) {
            if (is_turn_file_change_open_key(disclosure_id)
                || parse_markdown_link_key(disclosure_id)
                || is_user_message_key(disclosure_id)
                || !box.Contain(event.mouse().x, event.mouse().y)) {
                continue;
            }
            // Toggle relative to what is actually on screen: a card the user has never touched shows its default state, not `false`.
            const auto explicit_state = disclosure_expanded_.find(disclosure_id);
            const bool current = explicit_state != disclosure_expanded_.end()
                ? explicit_state->second
                : default_disclosure_expanded(disclosure_id);
            // Hold the header under the pointer. Following the bottom would
            // push it off the top as its rows open, and slide it away as a
            // reply streams below it.
            SetScrollIntent(ScrollIntent::UserHeld);
            scroll_anchor_->placement = transcript_viewport_.PlacementAt(box.y_min, !current);
            scroll_anchor_->follow_if_at_bottom = current;
            disclosure_expanded_[disclosure_id] = !current;
            return true;
        }
    }

    // Everything else of interest is the mouse wheel — route it through the
    // single shared handler. Returning false for plain clicks/drags leaves them
    // to FTXUI's text-selection machinery and never steals focus.
    return HandleWheel(event);
}

bool HistoryComponent::default_disclosure_expanded(const std::string& disclosure_id) const {
    // Tool cards are the only disclosures with a non-collapsed default. The key
    // is rebuilt from the snapshot rather than cached during render, so that
    // rendering stays side-effect free and safe to serve from the frame cache.
    const auto snapshot = get_messages_();
    if (!snapshot) {
        return false;
    }
    for (const auto& message : *snapshot) {
        for (std::size_t i = 0; i < message.tools.size(); ++i) {
            if (tool_disclosure_key(message.tools[i], i) == disclosure_id) {
                return tool_disclosure_defaults_expanded(message.tools[i]);
            }
        }
    }
    return false;
}

std::size_t HistoryComponent::compute_render_cache_key(
    const ConversationRenderOptions& options) const {
    std::size_t seed = 0;
    seed = combine_hash(seed, options.show_timestamps ? 1 : 0);
    seed = combine_hash(seed, options.show_spinner ? 1 : 0);
    seed = combine_hash(seed, options.show_reasoning ? 1 : 0);
    seed = combine_hash(seed, options.expand_system_details ? 1 : 0);
    seed = combine_hash(seed, options.expand_tool_results ? 1 : 0);
    seed = combine_hash(seed, options.show_diff_comparer_affordance ? 1 : 0);
    seed = combine_hash(seed, options.show_document_affordance ? 1 : 0);
    seed = combine_hash(seed, options.tool_result_preview_max_lines);
    // Which prompt is being edited marks its bubble, so the mark must rebuild.
    seed = combine_hash(seed, std::hash<std::string>{}(options.editing_user_message_id));
    // Colours resolve when cards are built, so a theme switch must rebuild.
    seed = combine_hash(seed, static_cast<std::size_t>(tui::active_theme()));
    // Per-message disclosure (▶/▼) toggle state — toggling a card must rebuild.
    // Accumulated with wrapping addition so the digest depends only on the set of
    // entries: `disclosure_expanded_` is unordered, and an order-sensitive fold
    // would change the key on every rehash and needlessly rebuild the transcript.
    std::size_t disclosure_digest = 0;
    for (const auto& [id, expanded] : disclosure_expanded_) {
        disclosure_digest += combine_hash(std::hash<std::string>{}(id), expanded ? 1 : 0);
    }
    seed = combine_hash(seed, disclosure_digest);
    return seed;
}

std::size_t HistoryComponent::combine_hash(std::size_t seed, std::size_t value) {
    constexpr std::size_t kMix = static_cast<std::size_t>(0x9e3779b97f4a7c15ULL);
    seed ^= value + kMix + (seed << 6) + (seed >> 2);
    return seed;
}

} // namespace tui
