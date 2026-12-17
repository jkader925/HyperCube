"""A child process on a pseudo-terminal (macOS / Linux). Qt-free, stdlib only.

The Support tab's terminal (HyperCube_Agent_SPEC.md, Stage 3) runs the user's
own login shell here; xterm.js draws it. A pty, not pipes, because agent CLIs
are full-screen terminal programs: they need a real tty to draw, read keys and
learn the window size.

`on_data(bytes)` and `on_exit(code)` are called from a reader THREAD — a GUI
must marshal them to its own thread.
"""
from __future__ import annotations

import errno
import fcntl
import os
import pty
import signal
import struct
import termios
import threading


def login_shell():
    return os.environ.get('SHELL') or '/bin/zsh'


def is_csh(shell):
    """csh/tcsh accept `-l` only as their SOLE argument (`tcsh -l -c …` exits
    with "Unknown option: `-l'"), and have no `command -v`."""
    return os.path.basename(shell or '').lstrip('-') in ('csh', 'tcsh')


class PtyProcess:
    def __init__(self, argv=None, env=None, cwd=None, cols=100, rows=30,
                 on_data=None, on_exit=None):
        self.argv = list(argv or [login_shell(), '-l'])
        self.env = dict(os.environ if env is None else env)
        # Not the terminal HyperCube was started from: inheriting its identity
        # makes zsh run Terminal.app's session save/restore against a session
        # that is not ours ("Restored session: …").
        for k in ('TERM_PROGRAM', 'TERM_PROGRAM_VERSION', 'TERM_SESSION_ID', 'ITERM_SESSION_ID',
                  'ITERM_PROFILE', 'LC_TERMINAL', 'LC_TERMINAL_VERSION', 'SHELL_SESSION_ID',
                  'VSCODE_INJECTION', 'TMUX', 'TMUX_PANE', 'STY'):
            self.env.pop(k, None)
        self.env['TERM_PROGRAM'] = 'HyperCube'
        self.env['TERM'] = 'xterm-256color'
        self.env.setdefault('COLORTERM', 'truecolor')
        self.env.setdefault('LANG', os.environ.get('LANG') or 'en_US.UTF-8')
        self.cwd = cwd
        self.cols, self.rows = int(cols), int(rows)
        self.on_data, self.on_exit = on_data, on_exit
        self.pid = None
        self.fd = None
        self.exit_code = None
        self._thread = None
        self._lock = threading.Lock()

    @property
    def alive(self):
        return self.pid is not None and self.exit_code is None

    def start(self):
        pid, fd = pty.fork()
        if pid == 0:                                    # child: become the program
            try:
                if self.cwd:
                    os.chdir(self.cwd)
                os.execvpe(self.argv[0], self.argv, self.env)
            except Exception as e:                      # exec failed: say why, then die
                os.write(2, f'cannot start {self.argv[0]}: {e}\r\n'.encode())
            finally:
                os._exit(127)
        self.pid, self.fd = pid, fd
        self.resize(self.cols, self.rows)
        self._thread = threading.Thread(target=self._read_loop, name='hypercube-pty', daemon=True)
        self._thread.start()
        return self

    def _read_loop(self):
        while True:
            try:
                data = os.read(self.fd, 65536)
            except OSError as e:
                if e.errno == errno.EINTR:
                    continue
                data = b''                                  # EIO: the child closed the pty
            if not data:
                break
            if self.on_data:
                try:
                    self.on_data(data)
                except Exception:
                    pass
        code = self._reap()
        try:
            os.close(self.fd)
        except OSError:
            pass
        if self.on_exit:
            try:
                self.on_exit(code)
            except Exception:
                pass

    def _reap(self, block=True):
        with self._lock:
            if self.exit_code is not None:
                return self.exit_code
            try:
                _pid, status = os.waitpid(self.pid, 0 if block else os.WNOHANG)
            except ChildProcessError:
                self.exit_code = -1
                return self.exit_code
            if _pid == 0:
                return None
            self.exit_code = (os.waitstatus_to_exitcode(status)
                              if hasattr(os, 'waitstatus_to_exitcode') else status)
            return self.exit_code

    def write(self, data):
        if not self.alive or self.fd is None:
            return
        if isinstance(data, str):
            data = data.encode('utf-8')
        view = memoryview(data)
        while view:
            try:
                n = os.write(self.fd, view)
            except BlockingIOError:
                continue
            except OSError:
                return
            view = view[n:]

    def resize(self, cols, rows):
        """TIOCSWINSZ; the kernel then sends SIGWINCH to the foreground job."""
        self.cols, self.rows = max(2, int(cols)), max(2, int(rows))
        if self.fd is None:
            return
        try:
            fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack('HHHH', self.rows, self.cols, 0, 0))
        except OSError:
            pass

    def terminate(self, timeout=2.0):
        """SIGHUP the session (what closing a terminal window does), then KILL."""
        if not self.alive:
            return self.exit_code
        for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(os.getpgid(self.pid), sig)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    os.kill(self.pid, sig)
                except OSError:
                    pass
            if self._thread is not None:
                self._thread.join(timeout)
            if self.exit_code is not None or self._reap(block=False) is not None:
                break
        return self.exit_code
