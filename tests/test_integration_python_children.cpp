#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#ifdef FILO_ENABLE_PYTHON
#include "core/tools/PythonManager.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <unistd.h>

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

// multiprocessing spawn and the resource tracker exec sys.executable through
// util.spawnv_passfds, below the Popen patch: they used to start Filo itself
// with `-c`, whose usage text drew over the user's tab, and the workers could
// not run at all because the host binary is not Python.
TEST_CASE("PythonManager keeps multiprocessing workers off Filo's terminal",
          "[integration][tools][python][regression]") {
    auto& pm = core::tools::PythonManager::get_instance();

    // Spawn unpickles the callable by importing its module in the child, so
    // the probe must live in a real file rather than in the REPL namespace.
    // A private directory: a predictable name in a shared /tmp can be
    // squatted by another local user before the file is created.
    std::string dir_template =
        (std::filesystem::temp_directory_path() / "filo_mp_XXXXXX").string();
    dir_template.push_back('\0');
    REQUIRE(::mkdtemp(dir_template.data()) != nullptr);
    const std::filesystem::path probe_dir(dir_template.c_str());
    const auto module = probe_dir / "probe.py";
    {
        std::ofstream out(module);
        out << "import os, sys, time\n"
               "def probe(fd, i):\n"
               "    print('worker-out', i)\n"
               "    print('worker-err', i, file=sys.stderr)\n"
               "    time.sleep(0.15)  # let the other workers boot and take items\n"
               "    try:\n"
               "        os.fstat(fd)\n"
               "        leaked = True\n"
               "    except OSError:\n"
               "        leaked = False\n"
               "    return (os.getpid(), os.isatty(0), os.isatty(1), os.isatty(2),\n"
               "            os.getsid(0) == os.getpid(), not leaked)\n";
    }
    REQUIRE(std::filesystem::exists(module));
    const auto result = pm.execute(
        "import os, sys\n"
        "sys.path.insert(0, \"" + probe_dir.string() + "\")\n"
        "import probe\n"
        "from concurrent.futures import ProcessPoolExecutor\n"
        "from functools import partial\n"
        "import multiprocessing\n"
        "# A host pipe without close-on-exec, like an MCP stdio session's.\n"
        "leak_r, pipe_w = os.pipe()\n"
        "# At a number no worker opens by itself, which would look like a leak.\n"
        "import fcntl\n"
        "leak_w = fcntl.fcntl(pipe_w, fcntl.F_DUPFD, 200)\n"
        "os.close(pipe_w)\n"
        "os.set_inheritable(leak_w, True)\n"
        "with ProcessPoolExecutor(3, mp_context=multiprocessing.get_context('spawn')) as ex:\n"
        "    rows = list(ex.map(partial(probe.probe, leak_w), range(6)))\n"
        "os.close(leak_r); os.close(leak_w)\n"
        "sys.path.remove(\"" + probe_dir.string() + "\")\n"
        "assert 'python' in os.path.basename(sys.executable).lower(), sys.executable\n"
        "assert all(row[0] != os.getpid() for row in rows), rows\n"
        "assert all(row[1:4] == (False, False, False) for row in rows), rows\n"
        "assert all(row[4] for row in rows), rows\n"
        "assert all(row[5] for row in rows), rows\n"
        "distinct = len({row[0] for row in rows})\n"
        "assert distinct >= 2, rows\n"
        "print('workers', distinct)\n",
        "mp-isolation");
    std::filesystem::remove_all(probe_dir);
    INFO(result.error);
    INFO(result.output);
    REQUIRE(result.success);
    CHECK_THAT(result.output, Catch::Matchers::ContainsSubstring("worker-out"));
    CHECK_THAT(result.output, Catch::Matchers::ContainsSubstring("worker-err"));
}

// Below subprocess and multiprocessing, code can still reach Filo's stdio and
// session directly: os.posix_spawn, os.spawn*, os.fork, pty.spawn, input(),
// sys.__stdout__, os.exec*. Filo's fds 1 and 2 are swapped onto a pipe for the
// probe, so anything written to them is caught here instead of on a screen.
TEST_CASE("PythonManager keeps low-level process paths off Filo's terminal",
          "[integration][tools][python][regression]") {
    auto& pm = core::tools::PythonManager::get_instance();
    const auto result = pm.execute(R"PY(
import os, sys, pty, fcntl
host_sid = os.getsid(0)
probe = ("import os, sys; print(sys.argv[1], os.getsid(0) == os.getpid()); "
         "os.write(2, (sys.argv[1] + '-native\\n').encode())")
leak_r, leak_w = os.pipe()
saved = [os.dup(1), os.dup(2)]
os.dup2(leak_w, 1); os.dup2(leak_w, 2)
try:
    pid = os.posix_spawn(sys.executable, [sys.executable, '-c', probe, 'posix-spawn'], os.environ)
    os.waitpid(pid, 0)
    pid = os.posix_spawnp('python3', ['python3', '-c', probe, 'posix-spawnp'], os.environ)
    os.waitpid(pid, 0)
    print('spawnv-status', os.spawnv(os.P_WAIT, sys.executable,
                                     [sys.executable, '-c', probe, 'spawnv']))
    pid = os.fork()
    if pid == 0:
        os.write(1, b'fork-leak\n')
        os.write(2, b'fork-leak\n')
        os.setsid()  # a daemon's own detach must still work
        os._exit(0 if os.getsid(0) == os.getpid() else 3)
    print('fork-own-session', os.waitpid(pid, 0)[1] == 0)
    pty.spawn([sys.executable, '-c', "import os, sys; print('pty-out', os.isatty(1)); sys.stdin.read()"])
    # The pattern Filo's own sessions use most to drive a TUI: pty.fork, exec
    # in the child, talk to it through the master fd.
    import select
    pid, fd = pty.fork()
    if pid == 0:
        os.execv('/bin/sh', ['sh', '-c', 'read line; echo "got:$line"; [ -t 0 ] && echo child-tty'])
    os.write(fd, b'hello\r')
    seen = b''
    while select.select([fd], [], [], 5)[0]:
        try:
            chunk = os.read(fd, 1024)
        except OSError:
            break
        if not chunk:
            break
        seen += chunk
    os.waitpid(pid, 0)
    os.close(fd)
    print('pty-harness', b'got:hello' in seen, b'child-tty' in seen)
    try:
        input()
        print('input-read')
    except EOFError:
        print('input-eof')
    print('dunder-routed', sys.__stdout__ is sys.stdout, sys.__stderr__ is sys.stderr)
    sys.__stdout__.write('dunder-write\n')
    try:
        os.execv('/bin/sh', ['sh', '-c', 'echo exec-leak'])
    except RuntimeError:
        print('exec-refused')
finally:
    os.dup2(saved[0], 1); os.dup2(saved[1], 2)
    os.close(saved[0]); os.close(saved[1]); os.close(leak_w)
fcntl.fcntl(leak_r, fcntl.F_SETFL, os.O_NONBLOCK)
try:
    leaked = os.read(leak_r, 65536)
except BlockingIOError:
    leaked = b''
os.close(leak_r)
print('host-fds', repr(leaked))
)PY", "low-level-isolation");
    INFO(result.error);
    INFO(result.output);
    REQUIRE(result.success);
    using Catch::Matchers::ContainsSubstring;
    CHECK_THAT(result.output, ContainsSubstring("posix-spawn True"));
    CHECK_THAT(result.output, ContainsSubstring("posix-spawn-native"));
    CHECK_THAT(result.output, ContainsSubstring("posix-spawnp True"));
    CHECK_THAT(result.output, ContainsSubstring("spawnv True"));
    CHECK_THAT(result.output, ContainsSubstring("spawnv-status 0"));
    CHECK_THAT(result.output, ContainsSubstring("fork-own-session True"));
    CHECK_THAT(result.output, ContainsSubstring("pty-out True"));
    CHECK_THAT(result.output, ContainsSubstring("pty-harness True True"));
    CHECK_THAT(result.output, ContainsSubstring("input-eof"));
    CHECK_THAT(result.output, ContainsSubstring("dunder-routed True True"));
    CHECK_THAT(result.output, ContainsSubstring("dunder-write"));
    CHECK_THAT(result.output, ContainsSubstring("exec-refused"));
    CHECK_THAT(result.output, ContainsSubstring("host-fds b''"));

    // A P_NOWAIT child belongs to the caller: ending the call must not reap
    // it, so a waitpid in a later call still finds it.
    const auto spawned = pm.execute(
        "import os, sys, time\n"
        "nowait = os.spawnv(os.P_NOWAIT, sys.executable, [sys.executable, '-c', 'print(42)'])\n"
        "time.sleep(0.3)\n", "low-level-isolation");
    REQUIRE(spawned.success);
    const auto reaped = pm.execute(
        "print('reaped', os.waitpid(nowait, 0) == (nowait, 0))\n", "low-level-isolation");
    INFO(reaped.error);
    CHECK_THAT(reaped.output, ContainsSubstring("reaped True"));
}

#endif // FILO_ENABLE_PYTHON
