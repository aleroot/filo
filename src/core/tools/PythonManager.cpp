#include "PythonManager.hpp"
#include "../logging/Logger.hpp"
#include "../utils/DetachedWorkTracker.hpp"
#include <pybind11/eval.h>
#include <condition_variable>
#include <cstdlib>
#include <thread>
#include <utility>
#include <Python.h>

namespace py = pybind11;

namespace core::tools {

namespace {

/// Installed once as sys.stdout/sys.stderr. A write goes to the capture of
/// the execute() call running on the writing thread, or of the call that
/// started that thread while it runs; anything else is discarded, because
/// the host's stdout is the user's terminal or a protocol channel, never a
/// place for stray Python output.
/// Swapping sys.stdout per call instead would make every call in the process
/// wait for the one before it: the streams are global, and two overlapping
/// swaps restore each other's buffers.
constexpr const char* kStreamRouterSource = R"PY(
import os, sys, threading

class _Capture:
    __slots__ = ('streams', 'active', 'drains')
    def __init__(self, out, err):
        self.streams = (out, err)
        self.active = True
        self.drains = []  # processes whose output this call is reading

_by_thread = {}
_threads = getattr(threading, '_active', {})

def _current():
    ident = threading.get_ident()
    capture = _by_thread.get(ident)
    if capture is None:
        # Looked up without current_thread(): for a thread Python did not
        # start, that registers a dummy Thread object that is never removed.
        capture = getattr(_threads.get(ident), '_filo_capture', None)
        if capture is not None and not capture.active:
            capture = None
    return capture

class _Router:
    def __init__(self, index, target):
        self._filo_index = index
        self._filo_target = target
    def _filo_stream(self):
        capture = _current()
        return self._filo_target if capture is None else capture.streams[self._filo_index]
    def write(self, text):
        return self._filo_stream().write(text)
    def writelines(self, lines):
        return self._filo_stream().writelines(lines)
    def flush(self):
        return self._filo_stream().flush()
    def __getattr__(self, name):
        return getattr(self._filo_stream(), name)

_original_start = threading.Thread.start
def _start(self, *args, **kwargs):
    capture = _current()
    if capture is not None:
        self._filo_capture = capture
    return _original_start(self, *args, **kwargs)
threading.Thread.start = _start

# A daemon thread outliving its call used to reach the real stdout here and
# draw over the TUI, so the fallback discards instead.
_discard = open(os.devnull, 'w')
_routers = (_Router(0, _discard), _Router(1, _discard))

# fd 0 is Filo's terminal too: input() would read the user's keystrokes.
_no_input = open(os.devnull, 'r')

def install():
    # Also undoes code that replaced the streams, as restoring them did. The
    # dunder originals are the terminal: code "restoring" sys.stdout from
    # sys.__stdout__ must get the router back, not the screen.
    sys.stdout, sys.stderr = _routers
    sys.__stdout__, sys.__stderr__ = _routers
    sys.stdin = sys.__stdin__ = _no_input

def begin(out, err):
    install()
    capture = _Capture(out, err)
    _by_thread[threading.get_ident()] = capture
    return capture

def end(capture):
    # A child that already exited has written everything; wait briefly for
    # its pipe to empty so the tail of its output reaches this call. A child
    # still running keeps its pipe, and what it writes later is dropped.
    _join_drains([process for process in capture.drains if process.poll() is not None])
    capture.active = False
    _by_thread.pop(threading.get_ident(), None)
    install()

install()

# The interpreter runs inside Filo, so a child it starts would inherit the
# TUI's terminal: fds 0-2 are the user's tab and it is the controlling
# terminal. A child could then resize it (`stty`), read keystrokes, or draw
# over the screen. Children start in their own session, read /dev/null, and
# what they print is captured into the call that started them, as the shell
# tool does for its commands.
import codecs, functools, inspect, subprocess, time

_popen_init = subprocess.Popen.__init__
_popen_signature = inspect.signature(_popen_init)

def _drain(fd, capture, index):
    decoder = codecs.getincrementaldecoder('utf-8')('replace')
    try:
        while True:
            chunk = os.read(fd, 65536)
            text = decoder.decode(chunk, not chunk)
            if text and capture.active:
                capture.streams[index].write(text)
            if not chunk:
                break
    finally:
        os.close(fd)

def _isolated_init(self, *args, **kwargs):
    bound = _popen_signature.bind(self, *args, **kwargs)
    arguments = bound.arguments
    if 'start_new_session' not in arguments and 'process_group' not in arguments:
        arguments['start_new_session'] = True
    if arguments.get('stdin') is None:
        arguments['stdin'] = subprocess.DEVNULL
    capture = _current()
    pipes = []
    try:
        for index, name in enumerate(('stdout', 'stderr')):
            if arguments.get(name) is not None:
                continue
            if capture is None:
                arguments[name] = subprocess.DEVNULL
                continue
            read_end, write_end = os.pipe()
            pipes.append((index, read_end, write_end))
            arguments[name] = write_end
        _popen_init(*bound.args, **bound.kwargs)
    except BaseException:
        for _, read_end, _ in pipes:
            os.close(read_end)
        raise
    finally:
        for _, _, write_end in pipes:
            os.close(write_end)
    self._filo_drains = []
    for index, read_end, _ in pipes:
        thread = threading.Thread(target=_drain, args=(read_end, capture, index), daemon=True)
        thread.start()
        self._filo_drains.append(thread)
    if pipes:
        capture.drains.append(self)

_popen_wait = subprocess.Popen.wait

def _join_drains(processes, grace=0.5):
    # A background grandchild (`cmd &`) can hold a pipe open long after the
    # child exits, so the whole wait shares one short deadline, and each child
    # is waited for once.
    deadline = time.monotonic() + grace
    for process in processes:
        for thread in getattr(process, '_filo_drains', ()):
            thread.join(max(0.0, deadline - time.monotonic()))
        process._filo_drains = []

def _wait(self, timeout=None):
    # Once the child exits, let its output land before the code goes on, so
    # subprocess.run() and os.system() print in order with the caller.
    code = _popen_wait(self, timeout)
    _join_drains([self])
    return code

subprocess.Popen.__init__ = _isolated_init
subprocess.Popen.wait = _wait

def _system(command):
    # os.system() runs through C system(), which the Popen patch cannot see.
    code = subprocess.call(command, shell=True)
    return code << 8 if code >= 0 else -code

os.system = _system

# multiprocessing starts its workers and its resource tracker with
# util.spawnv_passfds, which execs sys.executable keeping the parent's fds
# 0-2: the Popen patch above never sees them, so they drew over the TUI.
# Re-spawn them through that Popen. pass_fds with close_fds keeps exactly the
# handles multiprocessing passed, at their numbers, and closes every other
# descriptor inside the child, where no other thread can race it.
import multiprocessing.util as _mp_util

class _SpawnChild:
    # The caller reaps these children itself, so poll() must not wait: it
    # reports them finished once both output pipes reached EOF, or once the
    # caller has reaped the process (its last output is then in the pipe),
    # which is what end() joins drains on.
    def __init__(self, count, pid):
        self._filo_drains = [None] * count
        self._done = [False] * count
        self._pid = pid
    def poll(self):
        if all(self._done):
            return 0
        try:
            os.kill(self._pid, 0)
        except ProcessLookupError:
            return 0
        except OSError:
            pass
        return None

def _spawn_drain(fd, capture, index, child, slot):
    try:
        _drain(fd, capture, index)
    finally:
        child._done[slot] = True

def _child_stdio(actions, owned, pipes):
    # File actions giving a child /dev/null as stdin and, as stdout/stderr,
    # pipes drained into the calling call's capture (/dev/null without one).
    null = os.open(os.devnull, os.O_RDWR)
    owned.append(null)
    actions.append((os.POSIX_SPAWN_DUP2, null, 0))
    capture = _current()
    for index, fd in enumerate((1, 2)):
        if capture is None:
            actions.append((os.POSIX_SPAWN_DUP2, null, fd))
            continue
        read_end, write_end = os.pipe()
        pipes.append((index, read_end, write_end))
        owned.append(write_end)
        actions.append((os.POSIX_SPAWN_DUP2, write_end, fd))
    return capture

def _start_spawn_drains(pid, pipes, capture):
    if not pipes:
        return
    child = _SpawnChild(len(pipes), pid)
    for slot, (index, read_end, _) in enumerate(pipes):
        thread = threading.Thread(target=_spawn_drain,
                                  args=(read_end, capture, index, child, slot),
                                  daemon=True)
        thread.start()
        child._filo_drains[slot] = thread
    capture.drains.append(child)

def _caller_reaps(process):
    # The caller reaps this child with os.waitpid, maybe in a later call:
    # subprocess must never poll it (end() would) or reap it (__del__ and
    # _cleanup would), so the Popen is made inert and its drains are tracked
    # by pid instead.
    capture = _current()
    if capture is not None and any(entry is process for entry in capture.drains):
        capture.drains[:] = [entry for entry in capture.drains if entry is not process]
        child = _SpawnChild(len(process._filo_drains), process.pid)
        child._filo_drains = process._filo_drains
        capture.drains.append(child)
    process.returncode = 0
    return process.pid

def _isolated_spawnv_passfds(path, args, passfds):
    process = subprocess.Popen(list(args), executable=path, close_fds=True,
                               pass_fds=tuple(sorted(map(int, passfds))))
    return _caller_reaps(process)

_mp_util.spawnv_passfds = _isolated_spawnv_passfds

# Code may also start processes below subprocess. Each path gets the same
# isolation, or is refused where it would act on the host process itself.

# os.posix_spawn / os.posix_spawnp: own session unless the caller chose a
# process group, and Filo's stdio replaced first; the caller's own file
# actions run after, so an explicit redirection still wins. subprocess must
# not route through it, or its children would be isolated twice.
subprocess._USE_POSIX_SPAWN = False

def _isolated_posix_spawn(spawn):
    def isolated(path, argv, env, **kwargs):
        if not kwargs.get('setsid') and kwargs.get('setpgroup') is None:
            kwargs['setsid'] = True
        actions = []
        owned = []
        pipes = []
        try:
            capture = _child_stdio(actions, owned, pipes)
            kwargs['file_actions'] = actions + list(kwargs.get('file_actions') or ())
            pid = spawn(path, argv, env, **kwargs)
        except BaseException:
            for _, read_end, _ in pipes:
                os.close(read_end)
            raise
        finally:
            for fd in owned:
                os.close(fd)
        _start_spawn_drains(pid, pipes, capture)
        return pid
    return isolated

for _name in ('posix_spawn', 'posix_spawnp'):
    if hasattr(os, _name):
        setattr(os, _name, _isolated_posix_spawn(getattr(os, _name)))

# os.fork: the child is a copy of Filo holding its stdio and its session.
# It leaves the session and gets /dev/null as fds 0-2 before the caller's
# code runs, so whatever it then redirects or execs is its own choice.
# multiprocessing's fork context goes through here too. os.forkpty (and so
# pty.fork) is left alone: its child already has a session and a terminal of
# its own.
_os_fork = os.fork
_host_pid = os.getpid()

def _fork():
    pid = _os_fork()
    if pid == 0:
        try:
            _os_setsid()
        except OSError:
            pass
        null = os.open(os.devnull, os.O_RDWR)
        for fd in (0, 1, 2):
            os.dup2(null, fd)
        if null > 2:
            os.close(null)
    return pid

os.fork = _fork

# The child above already leads its own session, so its own os.setsid() (the
# double-fork daemon recipe, python-daemon) would now fail with EPERM: in a
# child that already leads its session, it succeeds without doing anything.
_os_setsid = os.setsid

def _setsid():
    if os.getpid() != _host_pid and os.getsid(0) == os.getpid():
        return None
    return _os_setsid()

os.setsid = _setsid

# os.spawn*: fork + exec in os.py, never through subprocess. Run it as a
# Popen, which the patch above isolates and captures.

def _spawnvef(mode, file, args, env, func):
    if not isinstance(args, (tuple, list)):
        raise TypeError('argv must be a tuple or a list')
    if not args or not args[0]:
        raise ValueError('argv first element cannot be empty')
    if func.__name__ in ('execv', 'execve') and os.sep not in file:
        file = os.path.join(os.curdir, file)  # execv does not search PATH
    process = subprocess.Popen(list(args), executable=file, env=env, close_fds=False)
    if mode == os.P_WAIT:
        return process.wait()
    return _caller_reaps(process)

if hasattr(os, '_spawnvef'):
    os._spawnvef = _spawnvef

# os.exec* in Filo's own process would replace Filo with the program, which
# then owns the user's terminal. Children (after os.fork) may still exec.
def _guarded_exec(original):
    # wraps keeps the name: os.spawn* tells execv from execvp by it.
    @functools.wraps(original)
    def guarded(*args, **kwargs):
        if os.getpid() == _host_pid:
            raise RuntimeError(
                'os.exec* would replace Filo itself; start the program with subprocess')
        return original(*args, **kwargs)
    return guarded

for _name in ('execv', 'execve'):
    setattr(os, _name, _guarded_exec(getattr(os, _name)))

# pty.spawn copies the child's output to fd 1 and forwards fd 0, both Filo's
# terminal, and sets that terminal raw. Run the child on its pseudo-terminal
# the same way, but print its output through sys.stdout (the call's capture)
# and give it end-of-input instead of the user's keystrokes.
import pty as _pty

def _pty_spawn(argv, master_read=None, stdin_read=None):
    if isinstance(argv, str):
        argv = (argv,)
    pid, master_fd = _pty.fork()
    if pid == _pty.CHILD:
        try:
            os.execlp(argv[0], *argv)
        finally:
            os._exit(127)
    read = master_read or (lambda fd: os.read(fd, 1024))
    decoder = codecs.getincrementaldecoder('utf-8')('replace')
    try:
        os.write(master_fd, b'\x04')
        while True:
            try:
                data = read(master_fd)
            except OSError:
                data = b''  # EIO once the child has closed the terminal
            if not data:
                break
            sys.stdout.write(decoder.decode(data))
        sys.stdout.write(decoder.decode(b'', True))
    finally:
        os.close(master_fd)
    return os.waitpid(pid, 0)[1]

_pty.spawn = _pty_spawn
)PY";

/// The embedded interpreter reports the host binary as sys.executable, so
/// anything that re-execs Python (multiprocessing spawn, pip, venv) would
/// start Filo with Python's arguments. Point it at the interpreter this
/// build links, preferring the venv the bootstrap selected.
constexpr const char* kPythonExecutableSource = R"PY(
import os as _os, sys as _sys
_executable = ''
if _sys.platform != 'win32':
    _version = f'python{_sys.version_info.major}.{_sys.version_info.minor}'
    _candidates = []
    # Version-matched names first across prefixes: a venv built with another
    # minor version must not win over the interpreter this build links. The
    # unversioned tier prefers the base prefix for the same reason.
    for _prefix in (_sys.prefix, _sys.base_prefix):
        _candidates.append(_os.path.join(_prefix, 'bin', _version))
    for _prefix in (_sys.base_prefix, _sys.prefix):
        _candidates.append(_os.path.join(_prefix, 'bin', 'python3'))
    _candidates.append(_os.path.join(_sys.base_prefix, 'Resources', 'Python.app',
                                     'Contents', 'MacOS', 'Python'))
    for _candidate in _candidates:
        if _os.path.isfile(_candidate) and _os.access(_candidate, _os.X_OK):
            _executable = _candidate
            break
if _executable:
    _sys.executable = _executable
    _sys._base_executable = _executable
)PY";

constexpr const char* kStreamRouterModule = "_filo_streams";

/**
 * @brief Captures what one execute() call prints, until finish() or the end
 *        of the scope, whichever comes first. Requires the GIL.
 */
class OutputCapture {
public:
    OutputCapture()
        : router_(py::module_::import(kStreamRouterModule)),
          out_(py::module_::import("io").attr("StringIO")()),
          err_(py::module_::import("io").attr("StringIO")()),
          capture_(router_.attr("begin")(out_, err_)) {}

    ~OutputCapture() {
        try {
            finish();
        } catch (...) {
            // Never throw from a destructor; the router stays installed and
            // a capture left active only receives this thread's writes.
        }
    }

    /** Stop capturing. Idempotent, so the caller can stop as soon as the
     *  code is done and the destructor becomes a no-op. */
    void finish() {
        if (!capture_) return;
        router_.attr("end")(capture_);
        capture_ = py::object();
    }

    /** Stdout, then stderr on its own line when there is any. */
    [[nodiscard]] std::string text() const {
        auto text = py::str(out_.attr("getvalue")()).cast<std::string>();
        const auto err = py::str(err_.attr("getvalue")()).cast<std::string>();
        if (!err.empty()) {
            if (!text.empty()) text += '\n';
            text += err;
        }
        return text;
    }

    OutputCapture(const OutputCapture&) = delete;
    OutputCapture& operator=(const OutputCapture&) = delete;

private:
    py::module_ router_;
    py::object  out_;
    py::object  err_;
    py::object  capture_;
};

/// How often a call waiting for its scope checks whether it was cancelled.
constexpr auto kScopePollInterval = std::chrono::milliseconds(50);

/// Runs a bootstrap snippet. Initialization holds the GIL but no Python
/// frame, so py::globals() is empty there and exec into it raises: each
/// snippet gets its own globals with builtins and reports through @p locals.
void exec_bootstrap(const char* source, py::dict& locals) {
    py::dict globals;
    globals["__builtins__"] = py::module_::import("builtins");
    py::exec(source, globals, locals);
}

} // namespace

PythonManager& PythonManager::get_instance() {
    // Intentionally leak the singleton to avoid Python finalization during
    // C++ static destruction, which is fragile in multi-threaded embed setups
    // and has caused shutdown crashes/hangs in practice.
    static PythonManager* instance = new PythonManager();
    return *instance;
}

PythonManager::~PythonManager() {
    try {
        if (!interpreter_) return;

        // If we released the GIL via PyEval_SaveThread(), we must restore the
        // original thread state before finalization. Finalizing without
        // restoring this state can crash during process teardown.
        if (main_thread_state_ != nullptr) {
            PyEval_RestoreThread(main_thread_state_);
            main_thread_state_ = nullptr;
            scopes_.clear();
            interpreter_.reset();
            return;
        }

        // Fallback path: interpreter exists but no saved main thread state.
        py::gil_scoped_acquire acquire;
        scopes_.clear();
        interpreter_.reset();
    } catch (...) {
        // Avoid throwing from static destruction. At process shutdown the OS
        // will reclaim remaining Python resources even if cleanup is partial.
    }
}

void PythonManager::ensure_initialized() {
    std::lock_guard<std::mutex> lock(init_mutex_);
    if (interpreter_) return;

    interpreter_ = std::make_unique<py::scoped_interpreter>();

    // Venv isolation
    const char* venv_env = std::getenv("FILO_PYTHON_VENV");
    if (venv_env && *venv_env) {
        try {
            py::dict locals;
            exec_bootstrap(R"(
import sys, os as _os
_venv = _os.environ.get('FILO_PYTHON_VENV', '')
if _venv and _os.path.isdir(_venv):
    _ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    _sp  = _os.path.join(_venv, 'lib', f'python{_ver}', 'site-packages')
    if _os.path.isdir(_sp) and _sp not in sys.path:
        sys.path.insert(0, _sp)
    sys.prefix      = _venv
    sys.exec_prefix = _venv
)", locals);
        } catch (const py::error_already_set& e) {
            core::logging::warn("PythonManager: venv setup failed: {}", e.what());
        }
    }

    try {
        py::dict locals;
        exec_bootstrap(kPythonExecutableSource, locals);
        if (py::str(locals["_executable"]).cast<std::string>().empty()) {
            core::logging::warn("PythonManager: no standalone interpreter beside the embedded "
                                "one; multiprocessing children stay off the terminal but "
                                "cannot run");
        }
    } catch (const py::error_already_set& e) {
        core::logging::warn("PythonManager: interpreter identity setup failed: {}", e.what());
    }

    try {
        py::object router = py::module_::import("types").attr("ModuleType")(kStreamRouterModule);
        py::exec(kStreamRouterSource, router.attr("__dict__"));
        py::module_::import("sys").attr("modules")[kStreamRouterModule] = router;
    } catch (const py::error_already_set& e) {
        // Calls then fail with the import error instead of mixing output.
        core::logging::error("PythonManager: stream routing setup failed: {}", e.what());
    }

    // Release the GIL to enable multi-threading and keep the returned main
    // thread state so we can restore it during shutdown before finalization.
    main_thread_state_ = PyEval_SaveThread();
    initialized_.store(true, std::memory_order_release);
}

std::shared_ptr<PythonManager::Scope> PythonManager::acquire_scope(std::string_view scope) {
    auto it = scopes_.find(scope);
    if (it == scopes_.end()) {
        auto created = std::make_shared<Scope>();
        created->globals["__builtins__"] = py::module_::import("builtins");
        it = scopes_.emplace(std::string(scope), std::move(created)).first;
    }
    return it->second;
}

void PythonManager::release(Scope& scope) {
    // Functions defined in the namespace reference it as their globals, so
    // the dict sits in a reference cycle: clear it to break the cycle, then
    // collect so whatever else the conversation built is freed now rather
    // than at the next automatic collection.
    try {
        scope.globals.clear();
        py::module_::import("gc").attr("collect")();
    } catch (const py::error_already_set& e) {
        core::logging::warn("PythonManager: releasing a namespace failed: {}", e.what());
    }
}

void PythonManager::retire(std::shared_ptr<Scope> scope) {
    if (!scope) return;
    if (scope->running > 0) {
        scope->retired = true;  // the last running call releases it
        return;
    }
    release(*scope);
}

void PythonManager::clear_scope(std::string_view scope) {
    if (!initialized_.load(std::memory_order_acquire)) return;
    {
        // A call still stuck in the old namespace no longer stands in the
        // way: the next call starts a new one.
        std::lock_guard lock(abandoned_mutex_);
        if (const auto it = abandoned_.find(scope); it != abandoned_.end()) abandoned_.erase(it);
    }
    py::gil_scoped_acquire acquire;
    const auto it = scopes_.find(scope);
    if (it == scopes_.end()) return;
    auto removed = std::move(it->second);
    scopes_.erase(it);
    retire(std::move(removed));
}

void PythonManager::move_scope(std::string_view from, std::string_view to) {
    if (from == to || !initialized_.load(std::memory_order_acquire)) return;
    py::gil_scoped_acquire acquire;
    const auto it = scopes_.find(from);
    if (it == scopes_.end()) return;
    auto moved = std::move(it->second);
    scopes_.erase(it);
    std::shared_ptr<Scope> displaced;
    if (const auto target = scopes_.find(to); target != scopes_.end()) {
        displaced = std::exchange(target->second, std::move(moved));
    } else {
        scopes_.emplace(std::string(to), std::move(moved));
    }
    {
        // A stuck call moves with its namespace, and leaves with the one it
        // displaces. (Brief, and never held while waiting for the GIL.)
        std::lock_guard lock(abandoned_mutex_);
        std::shared_ptr<Run> stuck;
        if (const auto source = abandoned_.find(from); source != abandoned_.end()) {
            stuck = std::move(source->second);
            abandoned_.erase(source);
        }
        if (stuck) {
            abandoned_.insert_or_assign(std::string(to), std::move(stuck));
        } else if (const auto target = abandoned_.find(to); target != abandoned_.end()) {
            abandoned_.erase(target);
        }
    }
    retire(std::move(displaced));
}

std::size_t PythonManager::scope_count() {
    if (!initialized_.load(std::memory_order_acquire)) return 0;
    py::gil_scoped_acquire acquire;
    return scopes_.size();
}

/**
 * @brief One cancellable execution, shared by the caller that waits for it,
 *        the thread that runs it, and the thread that interrupts it.
 */
struct PythonManager::Run {
    std::mutex              mutex;
    std::condition_variable settled;
    bool                    done = false;     // guarded by mutex
    PythonExecResult        result;           // guarded by mutex
    std::atomic<bool>       cancelled{false};
    // True while the run holds its scope: cleared before the scope is let go,
    // so a call that finds it false never waits behind this run.
    std::atomic<bool>       holds_scope{false};
    // Guarded by the GIL: true exactly while py::exec runs for this call, so
    // an interrupt can never land in code that is not this call's.
    bool                    in_exec = false;
    unsigned long           thread_id = 0;

    [[nodiscard]] bool finished() {
        std::lock_guard lock(mutex);
        return done;
    }
};

namespace {

PythonExecResult interrupted_result(std::string error, std::string output = {}) {
    return {.output = std::move(output), .success = false,
            .error = std::move(error), .interrupted = true};
}

} // namespace

PythonExecResult PythonManager::execute(const std::string& code, std::string_view scope_key) {
    return execute_in_scope(code, scope_key, nullptr);
}

PythonExecResult PythonManager::execute(const std::string& code,
                                        std::string_view scope_key,
                                        const std::function<bool()>& cancellation_requested,
                                        std::chrono::milliseconds grace) {
    if (!cancellation_requested) return execute(code, scope_key);
    if (cancellation_requested()) {
        return interrupted_result("Interrupted by the user before the code started.");
    }
    {
        std::lock_guard lock(abandoned_mutex_);
        if (const auto it = abandoned_.find(scope_key); it != abandoned_.end()) {
            if (it->second->holds_scope.load(std::memory_order_acquire)) {
                return {.success = false,
                        .error = "Not run: an earlier interrupted python call in this conversation "
                                 "is still blocked in a call that cannot be cut short (a "
                                 "subprocess wait, a socket or pipe read) and holds its namespace. "
                                 "It is released when that call returns; end whatever it waits "
                                 "for, start a new namespace with reset, or use another tool "
                                 "meanwhile."};
            }
            abandoned_.erase(it);
        }
    }

    // The code runs on its own thread so that this one can always answer the
    // interrupt, even while the code is stuck in a C call. Detached and
    // counted, like every other detached agent thread.
    auto run = std::make_shared<Run>();
    std::thread([this, run, code, scope = std::string(scope_key)] {
        const core::utils::DetachedWorkTracker::Guard detached_guard{
            core::utils::DetachedWorkTracker::instance()};
        PythonExecResult result;
        try {
            result = execute_in_scope(code, scope, run.get());
        } catch (const std::exception& e) {
            result = {.success = false, .error = std::string("Python execution failed: ") + e.what()};
        } catch (...) {
            result = {.success = false, .error = "Python execution failed with an unknown error."};
        }
        {
            std::lock_guard lock(run->mutex);
            run->result = std::move(result);
            run->done = true;
        }
        run->settled.notify_all();
    }).detach();

    constexpr auto kPollInterval = std::chrono::milliseconds(50);
    std::unique_lock lock(run->mutex);
    while (!run->settled.wait_for(lock, kPollInterval, [&] { return run->done; })) {
        if (!cancellation_requested()) continue;
        run->cancelled.store(true, std::memory_order_release);
        lock.unlock();
        interrupt(run);
        lock.lock();
        if (!run->settled.wait_for(lock, grace, [&] { return run->done; })) {
            lock.unlock();
            std::lock_guard abandoned_lock(abandoned_mutex_);
            abandoned_.insert_or_assign(std::string(scope_key), run);
            return interrupted_result(
                "Interrupted by the user. The code is blocked in a call that cannot be cut "
                "short, so it keeps running in the background until that call returns; "
                "later python calls in this conversation are refused until then, unless "
                "reset starts a new namespace.");
        }
        break;
    }
    return std::move(run->result);
}

void PythonManager::interrupt(std::shared_ptr<Run> run) {
    // Raising the exception needs the GIL, and code inside a C call that does
    // not release it would block whoever asks for it; so a helper thread asks,
    // never the caller. It re-raises until the code is gone, because Python
    // code may catch one KeyboardInterrupt (a bare `except:`) and carry on.
    std::thread([this, run = std::move(run)] {
        const core::utils::DetachedWorkTracker::Guard detached_guard{
            core::utils::DetachedWorkTracker::instance()};
        constexpr auto kRepeatInterval = std::chrono::milliseconds(200);
        while (!run->finished()) {
            if (initialized_.load(std::memory_order_acquire)) {
                const PyGILState_STATE gil = PyGILState_Ensure();
                if (run->in_exec) {
                    PyThreadState_SetAsyncExc(run->thread_id, PyExc_KeyboardInterrupt);
                }
                PyGILState_Release(gil);
            }
            std::unique_lock lock(run->mutex);
            run->settled.wait_for(lock, kRepeatInterval, [&] { return run->done; });
        }
    }).detach();
}

PythonExecResult PythonManager::execute_in_scope(const std::string& code,
                                                 std::string_view scope_key,
                                                 Run* run) {
    ensure_initialized();

    // Acquire the GIL before any Python C API calls.
    // This is safe to call from any thread after PyEval_SaveThread() was called
    // during initialization. The GIL is automatically released when this guard
    // goes out of scope (RAII).
    py::gil_scoped_acquire acquire;

    // Declared after the GIL guard, so the last reference to a retired
    // namespace is dropped while the GIL is still held.
    std::shared_ptr<Scope> scope;
    std::unique_lock<std::timed_mutex> busy;
    while (!busy) {
        scope = acquire_scope(scope_key);
        std::unique_lock candidate(scope->busy, std::defer_lock);
        {
            // The call running in this scope needs the GIL to finish.
            const py::gil_scoped_release released;
            while (!candidate.try_lock_for(kScopePollInterval)) {
                if (run && run->cancelled.load(std::memory_order_acquire)) {
                    return interrupted_result("Interrupted by the user before the code started.");
                }
            }
        }
        // A namespace cleared while this call waited is not run in: the
        // next lookup creates its successor.
        if (!scope->retired) busy = std::move(candidate);
    }
    if (run) run->holds_scope.store(true, std::memory_order_release);
    // Declared after `busy`, so the scope reads as free before it is.
    struct ScopeHold {
        Run* run;
        ~ScopeHold() {
            if (run) run->holds_scope.store(false, std::memory_order_release);
        }
    } const scope_hold{run};
    if (run && run->cancelled.load(std::memory_order_acquire)) {
        return interrupted_result("Interrupted by the user before the code started.");
    }

    ++scope->running;
    struct RunningGuard {
        PythonManager& manager;
        Scope& scope;
        ~RunningGuard() {
            if (--scope.running == 0 && scope.retired) manager.release(scope);
        }
    } running_guard{*this, *scope};

    PythonExecResult result;

    // Stops capturing on every exit path of the block below.
    OutputCapture capture;
    // Published and withdrawn under the GIL, which the interrupting thread
    // holds while it raises: the exception reaches this exec or nothing.
    struct ExecWindow {
        Run* run;
        explicit ExecWindow(Run* r) : run(r) {
            if (!run) return;
            run->thread_id = PyThread_get_thread_ident();
            run->in_exec = true;
        }
        ~ExecWindow() {
            if (!run) return;
            run->in_exec = false;
            // An exception raised as the code finished may still be pending;
            // drop it so it never surfaces in a later, unrelated call.
            PyThreadState_SetAsyncExc(run->thread_id, nullptr);
        }
    };
    try {
        const ExecWindow window{run};
        // Checked inside the window: a cancel that lands after this check
        // finds in_exec set and interrupts the exec instead.
        if (run && run->cancelled.load(std::memory_order_acquire)) {
            result.success = false;
        } else {
            // Use the scope's dict for both globals and locals so that function
            // definitions and assignments persist across calls (REPL semantics).
            py::exec(py::str(code), scope->globals, scope->globals);
            result.success = true;
        }
    } catch (const py::error_already_set& e) {
        result.success = false;
        result.error   = e.what();
    } catch (const std::exception& e) {
        result.success = false;
        result.error   = std::string("Python execution failed: ") + e.what();
    } catch (...) {
        result.success = false;
        result.error   = "Python execution failed with an unknown error.";
    }
    // Stop before reading the buffers, so nothing written afterwards (by a
    // thread the code started) lands in them.
    capture.finish();
    if (run && !result.success && run->cancelled.load(std::memory_order_acquire)) {
        result.interrupted = true;
        result.error = "Interrupted by the user (KeyboardInterrupt).";
    }

    result.output = capture.text();
    return result;
}

} // namespace core::tools
