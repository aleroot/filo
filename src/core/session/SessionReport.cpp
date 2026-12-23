#include "SessionReport.hpp"
#include "../budget/TokenUsageFormatters.hpp"
#include "../net/NetworkTraffic.hpp"
#include "../utils/PathUtils.hpp"
#include <ftxui/screen/string.hpp>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>
#include <sys/ioctl.h>
#include <unistd.h>

namespace core::session {

namespace {

constexpr int kMinBoxWidth = SessionReport::kMinBoxWidth;

// ANSI codes — used only when color is supported.
constexpr std::string_view kReset         = "\033[0m";
constexpr std::string_view kBold          = "\033[1m";
constexpr std::string_view kDim           = "\033[2m";
constexpr std::string_view kCyan          = "\033[36m";
constexpr std::string_view kGreen         = "\033[32m";
constexpr std::string_view kYellow        = "\033[33m";
constexpr std::string_view kYellowBright  = "\033[93m";
constexpr std::string_view kGray          = "\033[90m";

// Box-drawing characters (UTF-8).
constexpr std::string_view kH   = "─";
constexpr std::string_view kV   = "│";
constexpr std::string_view kTL  = "╭";
constexpr std::string_view kTR  = "╮";
constexpr std::string_view kBL  = "╰";
constexpr std::string_view kBR  = "╯";
constexpr std::string_view kML  = "├";
constexpr std::string_view kMR  = "┤";
constexpr std::string_view kEllipsis = "...";

std::string rep(std::string_view s, int n) {
    std::string out;
    out.reserve(s.size() * static_cast<std::size_t>(std::max(n, 0)));
    for (int i = 0; i < n; ++i) out += s;
    return out;
}

int display_width(std::string_view s) {
    return ftxui::string_width(s);
}

std::size_t utf8_next_codepoint(std::string_view s, std::size_t pos) {
    if (pos >= s.size()) return s.size();
    ++pos;
    while (pos < s.size() &&
           (static_cast<unsigned char>(s[pos]) & 0xC0u) == 0x80u) {
        ++pos;
    }
    return pos;
}

std::size_t utf8_prev_codepoint(std::string_view s, std::size_t pos) {
    if (pos == 0) return 0;
    --pos;
    while (pos > 0 &&
           (static_cast<unsigned char>(s[pos]) & 0xC0u) == 0x80u) {
        --pos;
    }
    return pos;
}

std::string trim_right_to_width(std::string s, int max_width) {
    if (max_width <= 0) return {};
    while (!s.empty() && display_width(s) > max_width) {
        const auto start = utf8_prev_codepoint(s, s.size());
        s.erase(start);
    }
    return s;
}

std::string trim_left_to_width(std::string s, int max_width) {
    if (max_width <= 0) return {};
    while (!s.empty() && display_width(s) > max_width) {
        const auto next = utf8_next_codepoint(s, 0);
        s.erase(0, next);
    }
    return s;
}

std::string ellipsize_right(std::string s, int max_width) {
    if (max_width <= 0) return {};
    if (display_width(s) <= max_width) return s;
    const int ellipsis_width = display_width(kEllipsis);
    if (max_width <= ellipsis_width) {
        return trim_right_to_width(std::string{kEllipsis}, max_width);
    }
    s = trim_right_to_width(std::move(s), max_width - ellipsis_width);
    return s + std::string{kEllipsis};
}

std::string ellipsize_left(std::string s, int max_width) {
    if (max_width <= 0) return {};
    if (display_width(s) <= max_width) return s;
    const int ellipsis_width = display_width(kEllipsis);
    if (max_width <= ellipsis_width) {
        return trim_right_to_width(std::string{kEllipsis}, max_width);
    }
    s = trim_left_to_width(std::move(s), max_width - ellipsis_width);
    return std::string{kEllipsis} + s;
}

std::string pad_right(std::string s, int width) {
    if (width <= 0) return {};
    s = trim_right_to_width(std::move(s), width);
    const int gap = width - display_width(s);
    if (gap > 0) {
        s.append(static_cast<std::size_t>(gap), ' ');
    }
    return s;
}

/// The box spans the terminal stdout is printed to, so a wider window shows
/// more of a long model name or path instead of an island of 64 columns.
int terminal_box_width() noexcept {
    winsize size{};
    if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &size) != 0 || size.ws_col == 0) {
        return kMinBoxWidth;
    }
    return std::max(kMinBoxWidth, static_cast<int>(size.ws_col) - 2);  // 2 borders
}

bool supports_color() noexcept {
    if (std::getenv("NO_COLOR") != nullptr) return false;
    if (const char* term = std::getenv("TERM"); term && std::string_view{term} == "dumb") return false;
    return isatty(STDOUT_FILENO) != 0;
}

std::string fmt_tokens(std::int32_t n) {
    return core::budget::formatters::CompactTokenCountFormatter{}.format(n);
}

std::string fmt_cost(double usd) {
    return core::budget::formatters::UsageCostFormatter{}.format(usd);
}

std::string fmt_duration(std::chrono::seconds s) {
    const std::int64_t total = s.count();
    if (total < 60)   return std::format("{}s", total);
    if (total < 3600) return std::format("{}m {}s", total / 60, total % 60);
    return std::format("{}h {}m", total / 3600, (total % 3600) / 60);
}

/// Draws the report's frame at one width: title, rules, label/value rows and
/// free-form lines. Sections say what to show; the box decides how it looks.
class Box {
public:
    static constexpr int kLabelWidth = 18;

    Box(int width, bool color) : width_(width), color_(color) {}

    [[nodiscard]] int width() const noexcept { return width_; }
    /// Room for a row's value, one cell short of the border so a long value
    /// never touches it.
    [[nodiscard]] int value_width() const noexcept { return width_ - kLabelWidth - 1; }
    [[nodiscard]] std::string_view paint(std::string_view code) const noexcept {
        return color_ ? code : std::string_view{};
    }

    void title(std::string_view text) const {
        const int text_width = display_width(text);
        const int left = std::max(0, (width_ - text_width) / 2);
        const int right = std::max(0, width_ - left - text_width);
        std::cout << '\n'
                  << paint(kGray) << kTL << rep(kH, left) << paint(kReset)
                  << paint(kBold) << paint(kYellowBright) << text << paint(kReset)
                  << paint(kGray) << rep(kH, right) << kTR << paint(kReset) << '\n';
    }

    void rule() const { edge(kML, kMR); }

    void close() const {
        edge(kBL, kBR);
        std::cout << '\n';
        std::cout.flush();
    }

    void row(std::string_view label, std::string value, std::string_view color = {}) const {
        line(std::format("{}{}{}{}{}{} ",
                         paint(kDim), pad_right(std::format("  {}", label), kLabelWidth),
                         paint(kReset),
                         paint(color), pad_right(std::move(value), value_width()),
                         paint(kReset)));
    }

    /// A line whose @p content already spans the inner width.
    void line(std::string_view content) const {
        std::cout << paint(kGray) << kV << paint(kReset) << content
                  << paint(kGray) << kV << paint(kReset) << '\n';
    }

private:
    void edge(std::string_view left, std::string_view right) const {
        std::cout << paint(kGray) << left << rep(kH, width_) << right << paint(kReset) << '\n';
    }

    int width_;
    bool color_;
};

void print_overview(const Box& box, const SessionStats::Snapshot& snap) {
    const auto wall = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now() - snap.started_at);
    box.row("Duration", fmt_duration(wall), kReset);
    box.row("Turns", std::to_string(snap.turn_count), kReset);
    if (snap.api_calls_total > 0) {
        const std::int32_t failed = snap.api_calls_total - snap.api_calls_success;
        box.row("API calls",
                std::format("{} (\xe2\x9c\x93 {} \xe2\x9c\x97 {})",
                            snap.api_calls_total, snap.api_calls_success, failed),
                failed > 0 ? kYellow : kGreen);
    }
    if (snap.tool_calls_total > 0) {
        const std::int32_t failed = snap.tool_calls_total - snap.tool_calls_success;
        box.row("Tool calls",
                std::format("{} total  ({} \xe2\x9c\x93  {} \xe2\x9c\x97)",
                            snap.tool_calls_total, snap.tool_calls_success, failed),
                failed > 0 ? kYellow : kGreen);
    }
}

void print_models(const Box& box, const std::vector<SessionStats::PerModelSnapshot>& models) {
    if (models.empty()) return;
    box.rule();

    constexpr int kIndent = 2;
    constexpr int kCallsWidth = 6;
    constexpr int kInputWidth = 9;
    constexpr int kOutputWidth = 9;
    constexpr int kMinCostWidth = 10;
    // The name column fits the longest name, so the numbers stay beside it
    // however wide the terminal; the cost column takes the rest.
    std::size_t longest = 0;
    for (const auto& m : models) {
        longest = std::max(longest, static_cast<std::size_t>(display_width(m.model)));
    }
    const int room = box.width() - kIndent - kCallsWidth - kInputWidth - kOutputWidth - kMinCostWidth;
    const int name_width = std::clamp(static_cast<int>(longest) + 1,
                                      Box::kLabelWidth - kIndent, room);
    const int cost_width = box.width() - kIndent - name_width
                         - kCallsWidth - kInputWidth - kOutputWidth;

    box.line(std::format("{}{}  {}{}{}{}{}{}",
                         box.paint(kBold), box.paint(kDim),
                         pad_right("Model", name_width), pad_right("Calls", kCallsWidth),
                         pad_right("Input", kInputWidth), pad_right("Output", kOutputWidth),
                         pad_right("Cost", cost_width), box.paint(kReset)));
    for (const auto& m : models) {
        const bool priced = m.cost_usd > 0.0;
        box.line(std::format(
            "  {}{}{}{}{}{}{}{}{}",
            pad_right(ellipsize_right(m.model, name_width - 1), name_width),
            box.paint(kCyan), pad_right(std::to_string(m.call_count), kCallsWidth), box.paint(kReset),
            pad_right(fmt_tokens(m.prompt_tokens), kInputWidth),
            pad_right(fmt_tokens(m.completion_tokens), kOutputWidth),
            box.paint(priced ? kYellow : kDim),
            pad_right(priced ? fmt_cost(m.cost_usd) : "-", cost_width), box.paint(kReset)));
    }
}

/// ↑ sent / ↓ received / Σ total in fixed sub-columns, so the "Tokens" and
/// "Network" rows line up under each other.
void traffic_row(const Box& box, std::string_view label,
                 std::string up, std::string down, std::string sum) {
    constexpr int kUpWidth = 12;
    constexpr int kDownWidth = 12;
    box.row(label,
            pad_right("\xe2\x86\x91" + std::move(up), kUpWidth)
                + pad_right("\xe2\x86\x93" + std::move(down), kDownWidth)
                + "\xce\xa3" + std::move(sum),
            kReset);
}

void print_totals(const Box& box, const core::budget::BudgetTracker& budget,
                  const SessionStats::Snapshot& snap, std::string_view session_id) {
    box.rule();
    const auto total = budget.session_total(session_id);
    traffic_row(box, "Tokens", fmt_tokens(total.prompt_tokens),
                fmt_tokens(total.completion_tokens), fmt_tokens(total.total_tokens));
    if (total.cached_prompt_tokens > 0) {
        box.row("Cached input", fmt_tokens(total.cached_prompt_tokens), kGreen);
    }
    if (total.cache_creation_prompt_tokens > 0) {
        box.row("Cache creation", fmt_tokens(total.cache_creation_prompt_tokens), kReset);
    }
    if (total.reasoning_tokens > 0) {
        box.row("Reasoning", fmt_tokens(total.reasoning_tokens), kCyan);
    }
    if (const auto& traffic = snap.network_traffic; !traffic.empty()) {
        traffic_row(box, "Network", core::net::format_bytes(traffic.bytes_sent),
                    core::net::format_bytes(traffic.bytes_received),
                    core::net::format_bytes(traffic.total_bytes()));
    }
    if (const double cost = budget.session_cost_usd(session_id); cost > 0.0) {
        box.row("Total cost", fmt_cost(cost), kYellow);
    }
}

void print_sandbox(const Box& box, const core::landrun::SandboxReport& sandbox) {
    box.rule();
    box.row("Sandbox", std::string(core::landrun::landrun_mode_name(sandbox.mode)), kReset);
    if (!sandbox.denials) {
        box.row("Blocked", "unknown: " + sandbox.unavailable, kDim);
        return;
    }
    const auto& denials = *sandbox.denials;
    if (denials.total() == 0) {
        box.row("Blocked", "nothing", kGreen);
        return;
    }
    box.row("Blocked", std::format("{} total", denials.total()), kReset);
    // Files and connections are what a reader should look at; system probes
    // are routine and tools cope without them.
    const auto kind = [&](std::string_view label, std::uint64_t count, std::string_view color) {
        if (count > 0) box.row(label, std::to_string(count), color);
    };
    kind("  Writes", denials.writes, kYellow);
    for (const auto& [target, count] : denials.write_targets) {
        const std::string times = std::format(" \xc3\x97{}", count);
        box.row("", ellipsize_left(target, box.value_width() - display_width(times)) + times,
                kReset);
    }
    kind("  Reads", denials.reads, kYellow);
    kind("  Network", denials.network, kYellow);
    kind("  System", denials.system, kDim);
}

void print_persistence(const Box& box, std::string_view session_id,
                       std::string_view session_file_path) {
    if (session_id.empty()) return;
    box.rule();
    box.row("Session ID", std::string(session_id), kReset);
    if (session_file_path.empty()) return;
    box.row("Saved to",
            ellipsize_left(core::utils::path::abbreviate_user_path(session_file_path),
                           box.value_width()),
            kReset);
    box.row("Resume with", std::format("filo --resume {}", session_id), kReset);
}

} // namespace

void SessionReport::print(const core::budget::BudgetTracker& budget,
                          const SessionStats::Snapshot& snap,
                          std::string_view session_id,
                          std::string_view session_file_path,
                          const std::optional<core::landrun::SandboxReport>& sandbox,
                          int box_width) {
    if (snap.turn_count == 0) return;

    const Box box(box_width > 0 ? std::max(kMinBoxWidth, box_width) : terminal_box_width(),
                  supports_color());
    box.title(" Session Summary ");
    print_overview(box, snap);
    print_models(box, snap.per_model);
    print_totals(box, budget, snap, session_id);
    if (sandbox) print_sandbox(box, *sandbox);
    print_persistence(box, session_id, session_file_path);
    box.close();
}

} // namespace core::session
