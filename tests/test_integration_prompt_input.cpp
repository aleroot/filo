#include <catch2/catch_test_macros.hpp>

#include "tui/PromptInput.hpp"

#include <ftxui/component/component_options.hpp>
#include <ftxui/screen/screen.hpp>

#include <algorithm>
#include <chrono>
#include <string>

using namespace ftxui;

namespace {

ftxui::Component make_input(std::string& content,
                            int& cursor,
                            bool multiline = false) {
    InputOption option;
    option.content = &content;
    option.cursor_position = &cursor;
    option.multiline = multiline;
    return tui::PromptInput(&content, "", option);
}

std::string make_big_document(int lines, const std::string& marker_line) {
    std::string content;
    content.reserve(static_cast<size_t>(lines) * 40);
    for (int i = 0; i < lines; ++i) {
        if (i == lines - 1) {
            content += marker_line;
        } else {
            content += "padding line number ";
            content += std::to_string(i);
        }
        content += '\n';
    }
    return content;
}

} // namespace

TEST_CASE("PromptInput - large document render cost is viewport-bounded",
          "[integration][prompt_input][perf]") {
    auto render_n = [](int lines, int iterations) {
        std::string content = make_big_document(lines, "end");
        int cursor = static_cast<int>(content.size());
        auto component = make_input(content, cursor, true);
        using clock = std::chrono::steady_clock;
        // The fastest frame: the others include whatever else the machine ran.
        auto fastest = clock::duration::max();
        for (int i = 0; i < iterations; ++i) {
            Element element = component->Render();
            Screen screen(90, 24);
            const auto start = clock::now();
            Render(screen, element);
            fastest = std::min(fastest, clock::now() - start);
        }
        return std::chrono::duration<double, std::milli>(fastest).count();
    };

    // Drawing costs the same whatever the document's size, because only the
    // lines in view become elements; one element per line was ~10x slower at
    // 5000 lines than at 500. Finding the lines still scans the text, which is
    // not timed here: it takes microseconds.
    const double small = render_n(500, 60);
    const double large = render_n(5000, 60);
    REQUIRE(large < 4.0 * small);
}
