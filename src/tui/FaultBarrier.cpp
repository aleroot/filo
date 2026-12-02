#include "FaultBarrier.hpp"

#include "TuiTheme.hpp"

#include "../core/logging/Logger.hpp"

#include <ftxui/component/event.hpp>
#include <ftxui/dom/node.hpp>

#include <exception>
#include <format>
#include <string>
#include <utility>

namespace tui {

struct FaultBarrier::State {
    Report report;
    ftxui::Element last_good;
    std::string last_fault;
    std::size_t faults = 0;

    void note(std::string_view phase, const std::exception_ptr& error) {
        ++faults;
        std::string what = "unknown exception";
        try {
            std::rethrow_exception(error);
        } catch (const std::exception& e) {
            what = e.what();
        } catch (...) {
        }
        std::string fault = std::format("internal error while {}: {}", phase, what);
        if (fault == last_fault) return;
        last_fault = std::move(fault);
        try {
            report(last_fault);
        } catch (...) {
            // A reporter that throws must not undo the barrier it serves.
        }
    }
};

namespace {

ftxui::Element fault_notice() {
    return ftxui::text(" \xe2\x9a\xa0  Filo hit an internal error drawing this screen. It was logged;"
                       " the session keeps running.")
        | ftxui::color(ColorWarn);
}

// Lays out and draws its child, and on a throw falls back to the last frame
// that drew (under a notice), then to the notice alone, so a fault in a custom
// element's layout or drawing is caught too: ftxui runs those after the
// render body has returned.
//
// Only a frame that drew becomes the last good one: a new frame that throws
// in layout must not displace the previous one, and a stand-in that throws is
// dropped rather than offered again.
class GuardedNode final : public ftxui::Node {
public:
    enum class Kind { Fresh, Replay };

    GuardedNode(ftxui::Element child, std::shared_ptr<FaultBarrier::State> state, Kind kind)
        : Node({std::move(child)}), state_(std::move(state)), kind_(kind) {}

    void ComputeRequirement() override {
        (void)guarded("laying out a frame", [&] { Node::ComputeRequirement(); });
    }

    void SetBox(ftxui::Box box) override {
        Node::SetBox(box);
        (void)guarded("laying out a frame", [&] { children_[0]->SetBox(box); });
    }

    void Check(Status* status) override {
        (void)guarded("laying out a frame", [&] { Node::Check(status); });
    }

    void Select(ftxui::Selection& selection) override {
        (void)guarded("selecting text", [&] { Node::Select(selection); });
    }

    void Render(ftxui::Screen& screen) override {
        if (guarded("drawing a frame", [&] { Node::Render(screen); })) {
            if (kind_ == Kind::Fresh && stage_ == Stage::Child) state_->last_good = children_[0];
            return;
        }
        // The stand-in draws over what was half drawn; if it fails as well,
        // the notice it falls back to cannot.
        if (!guarded("drawing a frame", [&] { Node::Render(screen); })) Node::Render(screen);
    }

    std::string GetSelectedContent(ftxui::Selection& selection) override {
        std::string content;
        (void)guarded("copying a selection",
                      [&] { content = Node::GetSelectedContent(selection); });
        return content;
    }

private:
    enum class Stage { Child, Replay, Notice };

    // False when @p step threw and a stand-in took the child's place.
    template <typename Step>
    bool guarded(std::string_view phase, Step&& step) {
        try {
            step();
            return true;
        } catch (...) {
            state_->note(phase, std::current_exception());
            fall_back();
            return false;
        }
    }

    void fall_back() {
        if (stage_ == Stage::Notice) return;
        if (stage_ == Stage::Child && kind_ == Kind::Fresh && state_->last_good) {
            stage_ = Stage::Replay;
            if (adopt(ftxui::vbox({fault_notice(), state_->last_good | ftxui::flex}))) return;
        }
        if (stage_ == Stage::Replay || kind_ == Kind::Replay) state_->last_good = nullptr;
        stage_ = Stage::Notice;
        (void)adopt(fault_notice());
    }

    // Lays @p element out in this node's place; false when that throws.
    bool adopt(ftxui::Element element) {
        children_[0] = std::move(element);
        try {
            children_[0]->ComputeRequirement();
            requirement_ = children_[0]->requirement();
            children_[0]->SetBox(box_);
            return true;
        } catch (...) {
            state_->note("laying out a frame", std::current_exception());
            return false;
        }
    }

    std::shared_ptr<FaultBarrier::State> state_;
    Kind kind_;
    Stage stage_ = Stage::Child;
};

class EventBarrier final : public ftxui::ComponentBase {
public:
    EventBarrier(ftxui::Component inner, std::shared_ptr<FaultBarrier::State> state)
        : state_(std::move(state)) {
        Add(std::move(inner));
    }

    bool OnEvent(ftxui::Event event) override {
        try {
            return ComponentBase::OnEvent(std::move(event));
        } catch (...) {
            state_->note("handling input", std::current_exception());
            return true;
        }
    }

private:
    std::shared_ptr<FaultBarrier::State> state_;
};

} // namespace

FaultBarrier::FaultBarrier(Report report) : state_(std::make_shared<State>()) {
    state_->report = report ? std::move(report) : Report([](std::string_view what) {
        core::logging::error("{}", what);
    });
}

FaultBarrier::Render FaultBarrier::guard_render(Render render) const {
    return [render = std::move(render), state = state_]() -> ftxui::Element {
        try {
            return std::make_shared<GuardedNode>(render(), state, GuardedNode::Kind::Fresh);
        } catch (...) {
            state->note("building a frame", std::current_exception());
        }
        if (!state->last_good) return fault_notice();
        return std::make_shared<GuardedNode>(
            ftxui::vbox({fault_notice(), state->last_good | ftxui::flex}),
            state,
            GuardedNode::Kind::Replay);
    };
}

ftxui::Component FaultBarrier::guard_events(ftxui::Component inner) const {
    return std::make_shared<EventBarrier>(std::move(inner), state_);
}

std::size_t FaultBarrier::faults() const noexcept {
    return state_->faults;
}

} // namespace tui
