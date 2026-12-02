#include <catch2/catch_test_macros.hpp>

#include "tui/FaultBarrier.hpp"

#include <ftxui/component/component.hpp>
#include <ftxui/component/event.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/dom/node.hpp>
#include <ftxui/screen/screen.hpp>

#include <stdexcept>
#include <string>
#include <vector>

using namespace ftxui;

namespace {

struct Reports {
    std::vector<std::string> seen;
    tui::FaultBarrier::Report sink() {
        return [this](std::string_view what) { seen.emplace_back(what); };
    }
};

std::string draw(const Element& element) {
    auto screen = Screen::Create(Dimension::Fixed(120), Dimension::Fixed(4));
    ftxui::Render(screen, element);
    return screen.ToString();
}

// An element whose layout or drawing throws, like a custom node with a bug.
class ThrowingNode final : public Node {
public:
    enum class Phase { Layout, Draw };
    explicit ThrowingNode(Phase phase) : phase_(phase) {}
    void ComputeRequirement() override {
        if (phase_ == Phase::Layout) throw std::out_of_range("layout bug");
        requirement_.min_x = 1;
        requirement_.min_y = 1;
    }
    void Render(Screen&) override {
        if (phase_ == Phase::Draw) throw std::out_of_range("draw bug");
    }

private:
    Phase phase_;
};

} // namespace

TEST_CASE("A frame that throws shows the last good frame and is reported once",
          "[tui][fault-barrier]") {
    Reports reports;
    const tui::FaultBarrier barrier(reports.sink());
    bool fail = false;
    auto render = barrier.guard_render([&]() -> Element {
        if (fail) throw std::out_of_range("basic_string_view::substr");
        return text("conversation so far");
    });

    CHECK(draw(render()).find("conversation so far") != std::string::npos);

    fail = true;
    std::string frame;
    REQUIRE_NOTHROW(frame = draw(render()));
    CHECK(frame.find("conversation so far") != std::string::npos);
    CHECK(frame.find("internal error") != std::string::npos);
    REQUIRE_NOTHROW(frame = draw(render()));

    // Sixty identical faults a second must not flood the log.
    CHECK(barrier.faults() == 2);
    REQUIRE(reports.seen.size() == 1);
    CHECK(reports.seen.front() == "internal error while building a frame: basic_string_view::substr");

    fail = false;
    frame = draw(render());
    CHECK(frame.find("internal error") == std::string::npos);
}

TEST_CASE("A Renderer whose body threw still runs its body on the next frame",
          "[tui][fault-barrier]") {
    // ComponentBase::Render leaves its in_render flag set when OnRender throws;
    // a guard around Render() instead of inside the body would leave the
    // component drawing its children forever after.
    const tui::FaultBarrier barrier([](std::string_view) {});
    int calls = 0;
    auto component = Renderer(barrier.guard_render([&]() -> Element {
        if (++calls == 2) throw std::runtime_error("once");
        return text("frame " + std::to_string(calls));
    }));

    CHECK(draw(component->Render()).find("frame 1") != std::string::npos);
    REQUIRE_NOTHROW(draw(component->Render()));
    CHECK(draw(component->Render()).find("frame 3") != std::string::npos);
}

TEST_CASE("A fault while laying out or drawing an element is caught",
          "[tui][fault-barrier]") {
    Reports reports;
    const tui::FaultBarrier barrier(reports.sink());

    for (const auto phase : {ThrowingNode::Phase::Layout, ThrowingNode::Phase::Draw}) {
        auto render = barrier.guard_render([&]() -> Element {
            return vbox({text("above"), std::make_shared<ThrowingNode>(phase)});
        });
        std::string frame;
        REQUIRE_NOTHROW(frame = draw(render()));
        CHECK(frame.find("internal error") != std::string::npos);
    }
    REQUIRE(reports.seen.size() == 2);
    CHECK(reports.seen[0] == "internal error while laying out a frame: layout bug");
    CHECK(reports.seen[1] == "internal error while drawing a frame: draw bug");
}

TEST_CASE("Only a frame that drew is kept to stand in for a broken one",
          "[tui][fault-barrier]") {
    const tui::FaultBarrier barrier([](std::string_view) {});
    enum class Next { Good, BadLayout, Throw };
    Next next = Next::Good;
    auto render = barrier.guard_render([&]() -> Element {
        switch (next) {
        case Next::Good: return text("drawn frame");
        case Next::BadLayout:
            return vbox({text("half built"),
                         std::make_shared<ThrowingNode>(ThrowingNode::Phase::Layout)});
        case Next::Throw: break;
        }
        throw std::runtime_error("build");
    });

    (void)draw(render());
    next = Next::BadLayout;
    const auto broken = draw(render());
    CHECK(broken.find("internal error") != std::string::npos);
    CHECK(broken.find("drawn frame") != std::string::npos);
    CHECK(broken.find("half built") == std::string::npos);
    // The frame that failed in layout never drew, so the one before it stands in.
    next = Next::Throw;
    const auto frame = draw(render());
    CHECK(frame.find("drawn frame") != std::string::npos);
    CHECK(frame.find("half built") == std::string::npos);
}

TEST_CASE("A stand-in frame that itself fails is dropped", "[tui][fault-barrier]") {
    const tui::FaultBarrier barrier([](std::string_view) {});
    bool fail_build = false;
    auto poisoned = std::make_shared<bool>(false);

    // Draws once, then throws on every later draw: a frame whose state went bad.
    class FlakyNode final : public Node {
    public:
        explicit FlakyNode(std::shared_ptr<bool> poisoned) : poisoned_(std::move(poisoned)) {}
        void ComputeRequirement() override {
            requirement_.min_x = 5;
            requirement_.min_y = 1;
        }
        void Render(Screen& screen) override {
            if (*poisoned_) throw std::runtime_error("stale");
            screen.PixelAt(box_.x_min, box_.y_min).character = "F";
        }

    private:
        std::shared_ptr<bool> poisoned_;
    };

    auto render = barrier.guard_render([&]() -> Element {
        if (fail_build) throw std::runtime_error("build");
        return std::make_shared<FlakyNode>(poisoned);
    });
    (void)draw(render());
    fail_build = true;
    *poisoned = true;
    REQUIRE_NOTHROW(draw(render()));  // the stand-in throws and is dropped
    const auto frame = draw(render());
    CHECK(frame.find("internal error") != std::string::npos);
    // Build, stand-in, build: a kept stand-in would have thrown a fourth time.
    CHECK(barrier.faults() == 3);
}

TEST_CASE("An input event that throws is reported and counts as handled",
          "[tui][fault-barrier]") {
    Reports reports;
    const tui::FaultBarrier barrier(reports.sink());
    auto inner = CatchEvent(Renderer([] { return text("x"); }), [](const Event&) -> bool {
        throw std::out_of_range("key handler");
    });
    auto guarded = barrier.guard_events(inner);

    bool handled = false;
    REQUIRE_NOTHROW(handled = guarded->OnEvent(Event::Character('a')));
    CHECK(handled);
    REQUIRE(reports.seen.size() == 1);
    CHECK(reports.seen.front() == "internal error while handling input: key handler");
}

TEST_CASE("A reporter that throws does not undo the barrier", "[tui][fault-barrier]") {
    const tui::FaultBarrier barrier([](std::string_view) { throw std::runtime_error("sink"); });
    auto render = barrier.guard_render([]() -> Element { throw 42; });
    REQUIRE_NOTHROW(draw(render()));
    CHECK(barrier.faults() == 1);
}
