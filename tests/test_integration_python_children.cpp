#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#ifdef FILO_ENABLE_PYTHON
#include "core/tools/PythonManager.hpp"

#include <chrono>

// Spawns real shells, `sleep` and background grandchildren through the
// embedded interpreter, so its outcome depends on the host's /bin/sh and
// terminal: an integration test, not a unit test.
TEST_CASE("PythonManager keeps the children it starts off Filo's terminal",
          "[integration][tools][python][regression]") {
    // A child used to inherit the TUI's tty as stdin/stdout/stderr and as its
    // controlling terminal: an `expect` script's bare `stty rows 50 columns
    // 140` resized the user's tab, and plain output drew over the screen.
    auto& pm = core::tools::PythonManager::get_instance();

    // `true`, not `:`: a failed redirection on a special builtin makes a
    // POSIX sh (dash, bash 5 as /bin/sh) exit before `|| echo no-tty` runs.
    const auto printed = pm.execute(
        "import subprocess\n"
        "subprocess.run(['sh', '-c', 'echo child-out; echo child-err >&2'])\n"
        "subprocess.run(['sh', '-c', 'true </dev/tty && echo has-tty || echo no-tty'],"
        " stderr=subprocess.DEVNULL)\n"
        "subprocess.run(['sh', '-c', 'cat; echo stdin-closed'])\n",
        "child-isolation");
    REQUIRE(printed.success);
    CHECK_THAT(printed.output, Catch::Matchers::ContainsSubstring("child-out"));
    CHECK_THAT(printed.output, Catch::Matchers::ContainsSubstring("child-err"));
    CHECK_THAT(printed.output, Catch::Matchers::ContainsSubstring("no-tty"));
    CHECK_THAT(printed.output, Catch::Matchers::ContainsSubstring("stdin-closed"));

    const auto session = pm.execute(
        "import os, subprocess\n"
        "p = subprocess.Popen(['sleep', '5'])\n"
        "print(os.getsid(p.pid) == p.pid)\n"
        "p.kill(); p.wait()\n"
        "print(subprocess.check_output(['echo', 'piped'], text=True).strip())\n"
        "print(os.system('echo via-system; exit 3'))\n",
        "child-isolation");
    REQUIRE(session.success);
    CHECK(session.output == "True\npiped\nvia-system\n768\n");

    // A background grandchild holds the pipe open; that costs one short
    // grace period, not a wait per pipe and again at the end of the call.
    const auto started = std::chrono::steady_clock::now();
    const auto background = pm.execute("import os\nos.system('sleep 3 &')\n", "child-isolation");
    REQUIRE(background.success);
    CHECK(std::chrono::steady_clock::now() - started < std::chrono::milliseconds(1500));
}

#endif // FILO_ENABLE_PYTHON
