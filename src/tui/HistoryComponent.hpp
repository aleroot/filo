#pragma once

#include "Conversation.hpp"
#include "TranscriptViewport.hpp"

#include <atomic>
#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <ftxui/component/component.hpp>
#include <ftxui/component/event.hpp>
#include <ftxui/screen/box.hpp>

namespace tui {

/// The edit gesture on a user prompt's bubble, the transcript's counterpart
/// of the thread tab's rename gesture: two left presses on the same cell of
/// the same bubble within kDoubleClickWindow, or one Option-click. A drag
/// between the presses is a text selection and cancels the gesture.
class UserMessageClickTracker {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr auto kDoubleClickWindow = std::chrono::milliseconds(400);

    /// Whether a left press on the bubble of @p key asks to edit it. Only
    /// presses reach this method; the caller leaves the first press of a
    /// possible double-click to FTXUI so a selection can still start.
    [[nodiscard]] bool edit_press(std::string_view key,
                                  const ftxui::Mouse& mouse,
                                  Clock::time_point now);

    /// A drag moved the pointer: any pending first press is a selection.
    void drag() { last_press_.reset(); }
    /// A press anywhere else: the next press on a bubble starts over.
    void forget() { last_press_.reset(); }

private:
    struct Press {
        std::string key;
        int x = 0;
        int y = 0;
        Clock::time_point at;
    };
    std::optional<Press> last_press_;
};

class HistoryComponent : public ftxui::ComponentBase {
public:
    using MessageSnapshot = std::shared_ptr<const std::vector<UiMessage>>;

    HistoryComponent(
        std::function<std::vector<UiMessage>()> get_messages,
        const std::atomic<size_t>& animation_tick,
        std::function<ConversationRenderOptions()> get_options);
    HistoryComponent(
        std::function<MessageSnapshot()> get_messages,
        const std::atomic<size_t>& animation_tick,
        std::function<ConversationRenderOptions()> get_options);

    ftxui::Element OnRender() override;
    bool Focusable() const override;
    bool OnEvent(ftxui::Event event) override;

    void ScrollUp(float amount);
    void ScrollDown(float amount);
    void ScrollPageUp();
    void ScrollPageDown();
    void JumpToMessage(std::size_t message_index, std::size_t message_count);
    /// Scrolls the card with @p message_id to the top of the screen, at the
    /// next frame that shows it, and holds it there until the user scrolls.
    void RevealMessage(std::string message_id);

    // Unconditionally snap to bottom and resume auto-follow.
    // Call this when the user submits a new turn.
    void ResetToBottom();

    // Helper for external controllers (e.g. input forwarding wheel events).
    bool HandleWheel(ftxui::Event event);

    /// Expands the named disclosures, so a host action reaches the same state a
    /// click would. Unknown keys are harmless: they simply never render.
    void ExpandDisclosures(const std::vector<std::string>& keys);

    /// Receives the key of a file-change affordance the user clicked
    /// (parse_turn_file_change_open_key names the file and the action).
    void SetFileChangeActionOpener(std::function<void(std::string_view key)> opener);

    /// Receives the target of a link the user clicked in a message. A click
    /// that becomes a drag is a selection, not a click.
    void SetLinkOpener(std::function<void(std::string_view href)> opener);

    /// Receives the hitbox key of a user prompt the user asked to edit
    /// (user_message_id_from_key names the UiMessage).
    void SetUserMessageEditOpener(std::function<void(std::string_view key)> opener);

    /// Tells which cells something else is drawn over, beside or on top of
    /// the transcript. FTXUI offers every mouse event to every component, so
    /// without it the wheel over a popover or a side pane scrolls the
    /// transcript instead. Pointer events in a covered cell are left alone.
    void SetPointerCover(std::function<bool(int x, int y)> covered);

    // Read-only introspection (used by unit tests and diagnostics).
    [[nodiscard]] bool  IsAutoScrollFollowing()  const noexcept;
    [[nodiscard]] bool  HasNewContentIndicator() const noexcept;
    [[nodiscard]] float ScrollPosition()         const noexcept;
    [[nodiscard]] std::size_t CacheBuildCount() const noexcept;
    [[nodiscard]] std::size_t ViewportBuildCount() const noexcept;
    [[nodiscard]] std::size_t MessageMeasureCount() const noexcept;
    [[nodiscard]] std::size_t CardBuildCount() const noexcept;

private:
    // ── Scroll-intent state machine ──────────────────────────────────────
    // FollowBottom: auto-scroll tracks new content (default).
    // UserHeld:     user explicitly scrolled away; auto-scroll is suspended.
    enum class ScrollIntent { FollowBottom, UserHeld };

    void SetScrollIntent(ScrollIntent intent);
    [[nodiscard]] bool  IsNearBottom()          const noexcept;
    [[nodiscard]] int CurrentFocusY() const noexcept;
    void ScrollByLines(int lines);

    bool OnMouseEvent(ftxui::Event event);

    // Folding hash of every option/disclosure signal that changes card layout.
    std::size_t compute_render_cache_key(const ConversationRenderOptions& options) const;
    static std::size_t combine_hash(std::size_t seed, std::size_t value);

    // Expanded state a disclosure shows before the user has ever toggled it.
    bool default_disclosure_expanded(const std::string& disclosure_id) const;

    std::function<MessageSnapshot()> get_messages_;
    const std::atomic<size_t>& animation_tick_;
    std::function<ConversationRenderOptions()> get_options_;

    ScrollIntent   scroll_intent_           = ScrollIntent::FollowBottom;
    bool           new_content_while_held_  = false;
    TranscriptViewport transcript_viewport_;
    std::shared_ptr<ConversationScrollAnchor> scroll_anchor_ =
        std::make_shared<ConversationScrollAnchor>();
    // Explicit user toggles only; absent entries fall back to the pure default.
    std::unordered_map<std::string, bool>        disclosure_expanded_;
    std::unordered_map<std::string, ftxui::Box>  disclosure_hitboxes_;
    std::function<void(std::string_view key)>    file_change_action_opener_;
    std::function<void(std::string_view href)>   link_opener_;
    std::function<void(std::string_view key)>    user_message_edit_opener_;
    UserMessageClickTracker                      user_message_clicks_;
    std::function<bool(int x, int y)>            pointer_covered_;
    /// The link under the last left press and where the press was. The link
    /// opens if the button is released where it was pressed.
    std::optional<std::string>                   pressed_link_;
    int                                          pressed_x_ = -1;
    int                                          pressed_y_ = -1;

    /// The target of the link drawn at (@p x, @p y), if any.
    [[nodiscard]] std::optional<std::string> LinkAt(int x, int y) const;
};

} // namespace tui
