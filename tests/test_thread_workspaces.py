"""Exercise thread workspace isolation through the real TUI (POSIX, Python 3).

Run: python3 tests/test_thread_workspaces.py /path/to/filo [--check-leaks] (macOS)
Uses temporary config/data and a dummy provider; no model requests are made.
"""

import fcntl
import json
import os
import pathlib
import pty
import re
import select
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import time

binary = str(pathlib.Path(sys.argv[1]).resolve())
with tempfile.TemporaryDirectory(prefix='filo-thread-smoke-') as tmp:
    root = pathlib.Path(tmp).resolve()
    first = root / 'mlx-llm'
    second = root / 'filo'
    for path in (first, second, first / 'nested', root / 'config' / 'filo'):
        path.mkdir(parents=True, exist_ok=True)
    (root / 'config' / 'filo' / 'config.json').write_text(json.dumps({
        'default_provider': 'openai', 'default_model_selection': 'manual',
        'providers': {'openai': {'type': 'openai', 'auth_type': 'api_key', 'api_key': 'test-only', 'model': 'gpt-4o-mini', 'base_url': 'http://127.0.0.1:1/v1'}},
    }))
    env = {'PATH': os.environ['PATH'], 'TERM': 'xterm-256color', 'LANG': 'en_US.UTF-8',
           'XDG_CONFIG_HOME': str(root / 'config'), 'XDG_DATA_HOME': str(root / 'data'), 'XDG_CACHE_HOME': str(root / 'cache')}
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(first)
        os.execve(binary, [binary, '--sandbox', 'off'], env)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack('HHHH', 45, 140, 0, 0))
    output = bytearray()
    def pump(duration=.1):
        if select.select([fd], [], [], duration)[0]:
            try:
                data = os.read(fd, 65536)
            except OSError:
                return
            output.extend(data)
            if b'\x1b[6n' in data:
                os.write(fd, b'\x1b[1;1R')
    def wait_for(check, label, timeout=12):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            pump()
            result = check()
            if result:
                return result
        raise AssertionError(label + '\n' + re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', output.decode(errors='replace'))[-5000:])
    def command(text):
        print('>', text, flush=True)
        os.write(fd, text.encode())
        # Let the autocomplete render before Enter, as in a terminal.
        end = time.monotonic() + .15
        while time.monotonic() < end:
            pump(.02)
        os.write(fd, b'\r')
    def named(name):
        # Read the current snapshot including any appended records.
        dump = subprocess.run([binary, '--dump-session', name], cwd=first,
                              env=env, capture_output=True)
        if dump.returncode == 0:
            session = json.loads(dump.stdout)
            if session.get('name') == name:
                return session
        return None
    try:
        wait_for(lambda: b'BUILD' in output or b'gpt-4o-mini' in output, 'startup')
        command('/rename first')
        one = wait_for(lambda: named('first'), 'first session saved')
        command('/new')
        wait_for(lambda: b'New thread started' in output, 'new thread')
        command('/workspace change ' + str(second))
        wait_for(lambda: b'Switched the working directory' in output, 'workspace changed')
        command('/rename second')
        two = wait_for(lambda: named('second'), 'second session saved')
        assert pathlib.Path(two['working_dir']) == second, two
        command('/resume ' + one['session_id'])
        command('!pwd > first-pwd.txt')
        wait_for(lambda: (first / 'first-pwd.txt').exists(), 'shell uses first workspace')
        assert (first / 'first-pwd.txt').read_text().strip() == str(first)
        wait_for(lambda: named('first') and named('first').get('messages'), 'shell history saved')
        assert pathlib.Path(named('first')['working_dir']) == first
        command('/init --with-prompt')
        wait_for(lambda: (first / 'FILO.md').exists(), 'init uses first workspace')
        assert not (second / 'FILO.md').exists()
        command('/new')
        command('/rename third')
        three = wait_for(lambda: named('third'), 'third session saved')
        assert pathlib.Path(three['working_dir']) == first, three
        # Start on 3. Wrap to 1, advance to 2, then park a draft with the
        # cursor before its final character. Send switches without redraws.
        left, right = b'\x1b[1;2D', b'\x1b[1;2C'
        os.write(fd, right + right + b'!pwd > second-pwd.tt' + b'\x1b[D')
        os.write(fd, left + left + b'!pwd > third-pwd.txt')  # 2 -> 1 -> 3
        os.write(fd, b'\x1b[50;5u' + b'\x1b[57;5u')  # Ctrl+2, missing Ctrl+9
        command('x')  # restored cursor turns .tt into .txt
        wait_for(lambda: (second / 'second-pwd.txt').exists(), 'shell uses second workspace')
        assert (second / 'second-pwd.txt').read_text().strip() == str(second)
        wait_for(lambda: named('second') and named('second').get('messages'), 'second shell saved')
        # The second Left wrapped to 3. Recover its draft by number.
        os.write(fd, b'\x1b[51;5u\r')
        wait_for(lambda: (first / 'third-pwd.txt').exists(), 'previous wraps to third')
        wait_for(lambda: 'third-pwd.txt' in json.dumps(named('third')), 'third draft restored')
        os.write(fd, b'\x1b[27;5;49~')  # modifyOtherKeys Ctrl+1
        command('!sleep 1 && pwd > background-pwd.txt')
        os.write(fd, right)
        wait_for(lambda: (first / 'background-pwd.txt').exists(), 'background shell workspace')
        wait_for(lambda: 'background-pwd.txt' in json.dumps(named('first').get('messages')),
                 'background thread saved while another tab is selected')
        assert pathlib.Path(named('first')['working_dir']) == first
        command('/resume ' + one['session_id'])
        command('/workspace change nested')
        command('/rename nested')
        nested = wait_for(lambda: named('nested'), 'relative workspace saved')
        assert pathlib.Path(nested['working_dir']) == first / 'nested', nested
        assert pathlib.Path(named('second')['working_dir']) == second
        assert pathlib.Path(named('third')['working_dir']) == first
        # Close a populated thread. Its live successor already owns a
        # workspace and lease, and the archived thread must remain resumable.
        os.write(fd, b'\x04')
        command('!pwd > successor-pwd.txt')
        wait_for(lambda: (second / 'successor-pwd.txt').exists(), 'close shows successor')
        wait_for(lambda: 'successor-pwd.txt' in json.dumps(named('second')), 'successor saved')
        assert 'background-pwd.txt' in json.dumps(named('nested')['messages'])
        output.clear()
        command('/resume ' + nested['session_id'])
        wait_for(lambda: b'Resumed session' in output, 'resume closed tab')
        command('!pwd > reopened-pwd.txt')
        wait_for(lambda: 'reopened-pwd.txt' in json.dumps(named('nested')['messages']),
                 'reopened session continues its archived history')
        cycles = []
        if '--check-leaks' in sys.argv[2:]:
            # Exercise enough owners that stale stack pointers cannot
            # hide the cycle of the most recently closed tab from leaks.
            for _ in range(5):
                output.clear()
                os.write(fd, b'\x0e')
                wait_for(lambda: b'started a new one' in output, 'new tab')
                os.write(fd, b'\x04')
                output.clear()
                wait_for(lambda: b'reopened-pwd.txt' in output, 'return to reopened tab')
            report = subprocess.run(['leaks', '-noContent', str(pid)],
                                    capture_output=True, text=True)
            assert 'leaks for' in report.stdout, report.stderr
            cycles = [line for line in report.stdout.splitlines()
                      if 'ROOT CYCLE' in line and ('core::agent::Agent' in line
                                                   or 'tui::ThreadRuntime' in line)]
        command('/quit')
        def exited_status():
            child, status = os.waitpid(pid, os.WNOHANG)
            return (child, status) if child else None
        exited = wait_for(exited_status, 'clean exit')
        assert exited[1] == 0, exited
        pid = None
        assert not cycles, cycles
        print('PASS: thread creation, keyboard navigation, draft restoration, close and resume, relative workspace changes, shell cwd, and saved workspace isolation', flush=True)
    finally:
        if pid is not None:
            try:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            except ProcessLookupError:
                pass
        os.close(fd)
