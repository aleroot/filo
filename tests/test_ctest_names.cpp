#include <catch2/catch_test_case_info.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/interfaces/catch_interfaces_registry_hub.hpp>
#include <catch2/interfaces/catch_interfaces_testcase.hpp>

#include <string>
#include <vector>

// CTest runs each test case by passing its name to the test binary
// (catch_discover_tests), so a name that starts with '-' reaches Catch2 as an
// unknown option and fails in CI only: running filo_tests directly passes.
TEST_CASE("No test case name starts with a dash", "[ctest]") {
    std::vector<std::string> offending;
    for (const auto& test : Catch::getRegistryHub().getTestCaseRegistry().getAllTests()) {
        const auto& name = test.getTestCaseInfo().name;
        if (name.starts_with('-')) offending.push_back(name);
    }
    for (const auto& name : offending) UNSCOPED_INFO("rename: " << name);
    CHECK(offending.empty());
}
