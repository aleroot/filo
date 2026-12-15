#pragma once

#include <compare>
#include <cstddef>
#include <format>
#include <functional>
#include <memory>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>

namespace core::utils {

/// An immutable string whose copies share one buffer. For payloads that are
/// copied far more often than changed: an inline image's data URL rides in
/// every snapshot of the conversation (each request, each save, each UI
/// copy), and a deep copy would duplicate megabytes each time. Assigning a
/// new value replaces the buffer; no copy can see another change.
class SharedString {
public:
    SharedString() noexcept = default;
    SharedString(std::string value)  // NOLINT(google-explicit-constructor)
        : value_(value.empty() ? nullptr : std::make_shared<const std::string>(std::move(value))) {}
    SharedString(std::string_view value)  // NOLINT(google-explicit-constructor)
        : SharedString(std::string(value)) {}
    SharedString(const char* value)  // NOLINT(google-explicit-constructor)
        : SharedString(std::string(value)) {}

    [[nodiscard]] const std::string& str() const noexcept {
        return value_ ? *value_ : empty_string();
    }
    operator const std::string&() const noexcept { return str(); }  // NOLINT
    operator std::string_view() const noexcept { return str(); }    // NOLINT

    [[nodiscard]] bool empty() const noexcept { return !value_; }
    [[nodiscard]] std::size_t size() const noexcept { return str().size(); }
    [[nodiscard]] std::size_t length() const noexcept { return size(); }
    [[nodiscard]] const char* data() const noexcept { return str().data(); }
    [[nodiscard]] const char* c_str() const noexcept { return str().c_str(); }
    [[nodiscard]] auto begin() const noexcept { return str().begin(); }
    [[nodiscard]] auto end() const noexcept { return str().end(); }
    [[nodiscard]] char operator[](std::size_t index) const noexcept { return str()[index]; }
    [[nodiscard]] char front() const noexcept { return str().front(); }
    [[nodiscard]] char back() const noexcept { return str().back(); }

    [[nodiscard]] bool starts_with(std::string_view prefix) const noexcept { return view().starts_with(prefix); }
    [[nodiscard]] bool starts_with(char prefix) const noexcept { return view().starts_with(prefix); }
    [[nodiscard]] bool ends_with(std::string_view suffix) const noexcept { return view().ends_with(suffix); }
    [[nodiscard]] bool ends_with(char suffix) const noexcept { return view().ends_with(suffix); }
    [[nodiscard]] bool contains(std::string_view text) const noexcept { return view().contains(text); }
    [[nodiscard]] bool contains(char text) const noexcept { return view().contains(text); }
    [[nodiscard]] std::size_t find(std::string_view text, std::size_t pos = 0) const noexcept {
        return view().find(text, pos);
    }
    [[nodiscard]] std::size_t find(char text, std::size_t pos = 0) const noexcept { return view().find(text, pos); }
    [[nodiscard]] std::size_t rfind(std::string_view text, std::size_t pos = std::string::npos) const noexcept {
        return view().rfind(text, pos);
    }
    [[nodiscard]] std::size_t rfind(char text, std::size_t pos = std::string::npos) const noexcept {
        return view().rfind(text, pos);
    }
    [[nodiscard]] std::size_t find_first_of(std::string_view set, std::size_t pos = 0) const noexcept {
        return view().find_first_of(set, pos);
    }
    [[nodiscard]] std::string substr(std::size_t pos = 0, std::size_t count = std::string::npos) const {
        return str().substr(pos, count);
    }

    void clear() noexcept { value_.reset(); }

    friend bool operator==(const SharedString& a, const SharedString& b) noexcept {
        return a.value_ == b.value_ || a.view() == b.view();
    }
    friend bool operator==(const SharedString& a, std::string_view b) noexcept { return a.view() == b; }
    friend bool operator==(const SharedString& a, const std::string& b) noexcept { return a.view() == b; }
    friend bool operator==(const SharedString& a, const char* b) noexcept { return a.view() == b; }
    friend auto operator<=>(const SharedString& a, const SharedString& b) noexcept { return a.view() <=> b.view(); }
    friend auto operator<=>(const SharedString& a, std::string_view b) noexcept { return a.view() <=> b; }

    friend std::string operator+(const SharedString& a, std::string_view b) {
        std::string out;
        out.reserve(a.size() + b.size());
        out.append(a.view()).append(b);
        return out;
    }
    friend std::string operator+(std::string_view a, const SharedString& b) {
        std::string out;
        out.reserve(a.size() + b.size());
        out.append(a).append(b.view());
        return out;
    }
    friend std::string operator+(const SharedString& a, const char* b) { return a + std::string_view(b); }
    friend std::string operator+(const char* a, const SharedString& b) { return std::string_view(a) + b; }
    friend std::string operator+(const SharedString& a, const std::string& b) { return a + std::string_view(b); }
    friend std::string operator+(const std::string& a, const SharedString& b) { return std::string_view(a) + b; }
    friend std::string& operator+=(std::string& a, const SharedString& b) { return a.append(b.view()); }
    friend std::ostream& operator<<(std::ostream& out, const SharedString& value) { return out << value.view(); }

private:
    [[nodiscard]] std::string_view view() const noexcept { return str(); }
    [[nodiscard]] static const std::string& empty_string() noexcept {
        static const std::string empty;
        return empty;
    }

    std::shared_ptr<const std::string> value_;
};

} // namespace core::utils

template <>
struct std::formatter<core::utils::SharedString, char> : std::formatter<std::string_view, char> {
    auto format(const core::utils::SharedString& value, std::format_context& context) const {
        return std::formatter<std::string_view, char>::format(std::string_view(value), context);
    }
};

template <>
struct std::hash<core::utils::SharedString> {
    std::size_t operator()(const core::utils::SharedString& value) const noexcept {
        return std::hash<std::string_view>{}(value);
    }
};
