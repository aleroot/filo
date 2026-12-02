#pragma once

#include <ftxui/component/component.hpp>
#include <ftxui/dom/elements.hpp>

#include <cstddef>
#include <functional>
#include <memory>
#include <string_view>

namespace tui {

/// Keeps an exception thrown while building, laying out or drawing a frame,
/// or while handling an input event, from aborting the TUI. An abort ends the
/// process before the turn in flight is saved, so one slicing bug in a
/// per-frame parser used to cost the whole turn's transcript.
///
/// Each distinct fault is reported once (a frame that keeps throwing would
/// otherwise report sixty times a second). A frame that throws is replaced by
/// the last frame that drew, under a one-line notice; an event that throws
/// counts as handled. Everything here runs on the UI thread.
class FaultBarrier {
public:
    using Render = std::function<ftxui::Element()>;
    using Report = std::function<void(std::string_view what)>;

    /// @p report receives each distinct fault; by default it is logged at
    /// error level, which the TUI shows in its stderr panel.
    explicit FaultBarrier(Report report = {});

    /// Guards a Renderer body. The guard must sit inside the body, not around
    /// ComponentBase::Render(): that sets an in_render flag a throw leaves
    /// set, after which the component never runs its body again.
    [[nodiscard]] Render guard_render(Render render) const;

    /// Guards the events @p inner and its children handle.
    [[nodiscard]] ftxui::Component guard_events(ftxui::Component inner) const;

    /// Faults caught so far, repeats included.
    [[nodiscard]] std::size_t faults() const noexcept;

    struct State;

private:
    std::shared_ptr<State> state_;
};

} // namespace tui
