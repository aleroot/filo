"""Drive the real status bar with SGR mouse events and an isolated model catalog."""

import fcntl
import json
import os
import pathlib
import pty
import re
import select
import signal
import struct
import sys
import tempfile
import termios
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer


release_catalog = threading.Event()


class Catalog(BaseHTTPRequestHandler):
    def do_GET(self):
        release_catalog.wait(5)
        body = json.dumps({'data': [{'id': 'gpt-5.4'}, {'id': 'gpt-5.4-test'}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


binary = str(pathlib.Path(sys.argv[1]).resolve())
with tempfile.TemporaryDirectory() as tmp, HTTPServer(('127.0.0.1', 0), Catalog) as server:
    root = pathlib.Path(tmp).resolve()
    config = root / 'config' / 'filo'
    config.mkdir(parents=True)
    (config / 'config.json').write_text(json.dumps({
        'default_provider': 'openai', 'default_model_selection': 'manual',
        'providers': {'openai': {
            'type': 'openai', 'auth_type': 'api_key', 'api_key': 'test-only',
            'model': 'gpt-5.4', 'base_url': f'http://127.0.0.1:{server.server_port}/v1',
        }},
    }))
    env = {'PATH': os.environ['PATH'], 'HOME': str(root), 'LANG': 'en_US.UTF-8',
           'TERM': 'xterm-256color', 'XDG_CONFIG_HOME': str(root / 'config'),
           'XDG_DATA_HOME': str(root / 'data'), 'XDG_CACHE_HOME': str(root / 'cache')}
    pid, fd = pty.fork()
    if pid == 0:
        os.chdir(root)
        os.execve(binary, [binary, '--sandbox', 'off', '--effort', 'high'], env)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack('HHHH', 45, 140, 0, 0))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def expect(pattern, action=''):
        if action:
            os.write(fd, action.encode())
        output = bytearray()
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            if not select.select([fd], [], [], .1)[0]:
                continue
            data = os.read(fd, 65536)
            if not data:
                break
            if b'\x1b[6n' in data:
                os.write(fd, b'\x1b[1;1R')
            output.extend(data)
            # FTXUI ends each terminal flush with NUL. Consume a whole
            # redraw so a previous menu's hints cannot satisfy the next check.
            if not output.endswith(b'\0'):
                continue
            text = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', output.decode(errors='replace'))
            match = re.search(pattern, text)
            if match:
                return match
        raise AssertionError(f'Expected {pattern!r} after {action!r}: {output[-1200:]!r}')

    def click(x, y=44):
        return f'\x1b[<0;{x};{y}M\x1b[<0;{x};{y}m'

    try:
        # The footer is one row above the window border. Locate each segment
        # from the real initial frame, before the first incremental redraw.
        footer = expect(r'[^\r\n]*openai · gpt-5\.4 · high').group()
        provider, model, effort = [footer.index(s) + 2 for s in ('openai', 'gpt-5.4', 'high')]
        expect('gpt-5.4▾', f'\x1b[<35;{model};44M')
        expect('updating list', click(model))
        release_catalog.set()
        expect('gpt-5.4-test')
        expect(r'gpt-5\.4-test▾', '\x1b[B\r')
        expect('Switch provider', click(provider))
        # Selecting the current provider restores its configured default.
        expect(r'gpt-5\.4 · high', '\r')
        expect('Reasoning effort', click(effort))
        # Low is the third of nine levels, above the two footer lines and border.
        expect('Set effort to low', click(effort + 5, 34))
        expect('Reasoning effort', click(effort))
        expect('low▾', '\x1b')
        expect('Reasoning effort', click(effort))
        expect('1pasted', '\x1b[200~1pasted\x1b[201~')
        print('PASS: hover, click, live catalog, keyboard switch, provider default, effort, Esc and paste')
    finally:
        release_catalog.set()
        server.shutdown()
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.close(fd)
        os.waitpid(pid, 0)
