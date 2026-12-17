"""The Support tab: a real terminal inside HyperCube, with an agent launcher.

HyperCube_Agent_SPEC.md, Stage 3. `TerminalWidget` = xterm.js (vendored in
hypercube_term/, drawn by QtWebEngine) ⇄ QWebChannel ⇄ HyperCube_Pty running
the user's login shell. `SupportPanel` puts a launcher over it: one button per
agent CLI the user may have installed. A click types that CLI's command into
the shell, already connected to this HyperCube's MCP server; when the CLI is
not installed it offers the official install command (typed, never run).

HyperCube never ships, bundles or modifies an agent CLI. It runs the program
the user installed, under the user's account; sign-in and usage are the CLI's
and the user's own business.
"""
from __future__ import annotations

import base64
import os
from pathlib import Path

from PyQt5.QtCore import Qt, QEvent, QObject, QTimer, QUrl, QUrlQuery, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (QApplication, QDialog, QHBoxLayout, QLabel, QPushButton, QStackedWidget,
                             QVBoxLayout, QWidget, QFrame)

import HyperCube_Agent as hcagent
import HyperCube_Pty as hcpty

ASSETS = Path(__file__).with_name('hypercube_term')

try:
    from PyQt5.QtWebChannel import QWebChannel
    from PyQt5.QtWebEngineWidgets import QWebEnginePage, QWebEngineView
    WEBENGINE_ERROR = None
except Exception as _e:                      # PyQtWebEngine not installed
    QWebEngineView = QWebEnginePage = QWebChannel = None
    WEBENGINE_ERROR = f'{type(_e).__name__}: {_e}'


# ── the agents the launcher offers ─────────────────────────────────────────
# command(url, token) -> argv typed into the shell. The token never appears in
# argv: Claude Code reads it from a 0600 config file, Codex from an env var.
AGENTS = {
    'claude': {
        'label': 'Claude Code', 'exe': 'claude',
        'command': lambda url, token: hcagent.claude_command(url, token),
        'install': 'curl -fsSL https://claude.ai/install.sh | bash',
        'docs': 'https://docs.anthropic.com/en/docs/claude-code/setup',
        'blurb': 'Anthropic. Sign in with a Claude subscription or an API key.'},
    'codex': {
        'label': 'Codex', 'exe': 'codex',
        'command': lambda url, token: hcagent.codex_command(url),
        'install': 'npm install -g @openai/codex',
        'docs': 'https://github.com/openai/codex',
        'blurb': 'OpenAI. Sign in with a ChatGPT plan or an API key.'},
}


def agent_argv(command, shell=None):
    """Run `command` inside the user's login + interactive shell (so it gets the
    PATH, conda, nvm … the user's terminal has), show it once, and leave the
    user in an ordinary shell when it exits. Typing it into a starting shell
    instead races the shell's start-up: it is echoed before the prompt and
    appears twice."""
    import shlex
    shell = shell or hcpty.login_shell()
    show = shlex.quote(f'$ {command}')
    script = f"printf '\\033[2m%s\\033[0m\\n' {show}; {command}; exec {shlex.quote(shell)} -l"
    if hcpty.is_csh(shell):
        # csh/tcsh refuse `-l` beside other flags; `-c` still reads ~/.tcshrc
        # (or ~/.cshrc), where csh users set PATH.
        return [shell, '-c', script]
    return [shell, '-l', '-i', '-c', script]


class _ClickReleasesFocus(QObject):
    """App-wide: a mouse press outside the terminal, while the terminal has the
    keyboard, moves focus to the clicked widget's window (so single-key
    shortcuts — C, D, G, L … — reach HyperCube). A widget that takes focus on a
    click (a text box) still gets it: Qt assigns that after this filter runs."""

    def __init__(self, term):
        super().__init__(term)
        self.term = term

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.MouseButtonPress and isinstance(obj, QWidget):
            try:
                view = self.term.view
                fw = QApplication.focusWidget()
                if fw is not None and _within(fw, view) and not _within(obj, view):
                    win = obj.window()
                    (win if win is not None else obj).setFocus(Qt.MouseFocusReason)
            except RuntimeError:                 # the terminal was deleted
                pass
        return False


def _within(w, ancestor):
    while w is not None:
        if w is ancestor:
            return True
        w = w.parentWidget()
    return False


def _remove_filter(f):
    app = QApplication.instance()
    if app is not None:
        try:
            app.removeEventFilter(f)
        except RuntimeError:
            pass


class _Page(QWebEnginePage if QWebEnginePage else object):
    def javaScriptConsoleMessage(self, level, msg, line, src):
        if os.environ.get('HYPERCUBE_TERM_DEBUG') or level >= 2:
            print(f'terminal js: {msg} ({src}:{line})')


class _Bridge(QObject):
    """Exposed to the page as `pty`. Slots are called from JavaScript."""
    output = pyqtSignal(str)          # base64 bytes -> xterm
    cleared = pyqtSignal()
    _data = pyqtSignal(bytes)         # reader thread -> GUI thread
    _exit = pyqtSignal(int)

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self._data.connect(lambda b: self.output.emit(base64.b64encode(b).decode('ascii')),
                           Qt.QueuedConnection)
        self._exit.connect(owner._on_exit, Qt.QueuedConnection)

    @pyqtSlot(str)
    def input(self, s):
        self.owner.send(s)

    @pyqtSlot(int, int)
    def resize(self, cols, rows):
        self.owner._size = (cols, rows)
        if self.owner.pty is not None:
            self.owner.pty.resize(cols, rows)

    @pyqtSlot(int, int)
    def ready(self, cols, rows):
        self.owner._on_page_ready(cols, rows)


class TerminalWidget(QWidget):
    """xterm.js running a program on a pty (default: the user's login shell)."""
    started = pyqtSignal()
    exited = pyqtSignal(int)
    page_ready = pyqtSignal()

    def __init__(self, parent=None, font_px=12):
        super().__init__(parent)
        if QWebEngineView is None:
            raise RuntimeError(f'QtWebEngine is not available ({WEBENGINE_ERROR}). '
                               'Install it with:  pip install PyQtWebEngine')
        self.pty = None
        self._size = (100, 30)
        self._ready = False
        self._pending_start = None
        self._pending_input = []
        self._after_prompt = []          # lines to type once the shell has settled
        self._quiet = QTimer(self)
        self._quiet.setSingleShot(True)
        self._quiet.timeout.connect(self._flush_after_prompt)
        self._give_up = QTimer(self)     # a shell that never goes quiet still gets them
        self._give_up.setSingleShot(True)
        self._give_up.timeout.connect(self._flush_after_prompt)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.view = QWebEngineView(self)
        self.view.setPage(_Page(self.view))
        self.view.setContextMenuPolicy(Qt.NoContextMenu)
        lay.addWidget(self.view)
        self.bridge = _Bridge(self)
        self.bridge._data.connect(self._on_output, Qt.QueuedConnection)
        self.channel = QWebChannel(self.view.page())
        self.channel.registerObject('pty', self.bridge)
        self.view.page().setWebChannel(self.channel)
        url = QUrl.fromLocalFile(str(ASSETS / 'terminal.html'))
        q = QUrlQuery()
        q.addQueryItem('fs', str(int(font_px)))
        url.setQuery(q)
        self.view.load(url)
        # A web view keeps the keyboard until something takes it, and HyperCube's
        # plot canvases never take focus, so clicking the cube left keys going to
        # the shell. Any click outside the terminal now hands the keyboard back.
        self._focus_guard = _ClickReleasesFocus(self)
        QApplication.instance().installEventFilter(self._focus_guard)
        self.destroyed.connect(lambda *_: _remove_filter(self._focus_guard))

    # page ↔ pty -------------------------------------------------------------
    def _on_page_ready(self, cols, rows):
        self._size = (cols, rows)
        self._ready = True
        self.page_ready.emit()
        if self._pending_start is not None:
            args = self._pending_start
            self._pending_start = None
            self.start(**args)

    def start(self, argv=None, env=None, cwd=None):
        """Start the program; deferred until the page has measured its size."""
        if not self._ready:
            self._pending_start = {'argv': argv, 'env': env, 'cwd': cwd}
            return
        self.terminate()
        self.bridge.cleared.emit()
        cols, rows = self._size
        self.pty = hcpty.PtyProcess(argv, env=env, cwd=cwd, cols=cols, rows=rows,
                                    on_data=self.bridge._data.emit,
                                    on_exit=self.bridge._exit.emit)
        self.pty.start()
        self.started.emit()
        for chunk in self._pending_input:
            self.pty.write(chunk)
        self._pending_input = []
        self.view.setFocus()

    def send(self, text):
        if self.pty is not None and self.pty.alive:
            self.pty.write(text)
        else:
            self._pending_input.append(text)

    def type_line(self, text, enter=True):
        self.send(text + ('\r' if enter else ''))

    def type_after_prompt(self, text, enter=True, quiet_ms=350, max_ms=8000):
        """Type `text` once the shell's start-up output has gone quiet (its
        prompt is up). Typed earlier, the tty echoes it before the prompt and
        the user sees the command twice."""
        self._after_prompt.append(text + ('\r' if enter else ''))
        self._quiet_ms = quiet_ms
        self._give_up.start(max_ms)

    def _on_output(self, _data):
        if self._after_prompt:
            self._quiet.start(getattr(self, '_quiet_ms', 350))

    def _flush_after_prompt(self):
        self._quiet.stop()
        self._give_up.stop()
        lines, self._after_prompt = self._after_prompt, []
        for t in lines:
            self.send(t)

    def _on_exit(self, code):
        msg = f'\r\n\x1b[2m[process exited with code {code}]\x1b[0m\r\n'
        self.bridge.output.emit(base64.b64encode(msg.encode()).decode('ascii'))
        self.exited.emit(code)

    @property
    def alive(self):
        return self.pty is not None and self.pty.alive

    def terminate(self):
        if self.pty is not None and self.pty.alive:
            self.pty.terminate()

    def buffer_text(self, callback):
        """The terminal's text (for tests and diagnostics), via callback."""
        self.view.page().runJavaScript('window.hcBufferText ? hcBufferText() : ""', callback)


class SupportPanel(QDialog):
    """The Workbench 'Support' tab: launcher page → terminal page."""

    def __init__(self, viewer, parent=None, find_cli=None, run_bg=None):
        super().__init__(parent or viewer)
        self.viewer = viewer
        self._find_cli = find_cli or hcagent.find_cli
        self._run_bg = run_bg                 # run_bg(fn, on_done): background call
        self.term = None
        self.agent = None
        self.setWindowTitle('Support Astronomer (experimental)')
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        self.stack = QStackedWidget(self)
        outer.addWidget(self.stack)
        self._build_launcher()
        self._build_terminal_page()

    # launcher ---------------------------------------------------------------
    def _build_launcher(self):
        page = QWidget()
        v = QVBoxLayout(page)
        title = QLabel('<b>Support Astronomer</b> <span style="color:#f59e0b">(experimental)</span> — an AI agent that can see and drive this '
                       'HyperCube window')
        title.setWordWrap(True)
        v.addWidget(title)
        intro = QLabel('Choose the agent you have installed. It starts in a terminal here, '
                       'already connected to HyperCube; you talk to it there and watch it work '
                       'in the main window. It runs <i>your own</i> copy of the program under '
                       'your own sign-in and plan — HyperCube does not ship it or see your '
                       'credentials. Slow or file-writing steps always ask you first.')
        intro.setWordWrap(True)
        intro.setStyleSheet('color:#94a3b8;')
        v.addWidget(intro)
        row = QHBoxLayout()
        self.agent_buttons = {}
        for key, a in AGENTS.items():
            b = QPushButton(a['label'])
            b.setMinimumHeight(34)
            b.setToolTip(a['blurb'])
            b.clicked.connect(lambda _=False, k=key: self.choose(k))
            row.addWidget(b)
            self.agent_buttons[key] = b
        plain = QPushButton('Plain terminal')
        plain.setMinimumHeight(34)
        plain.setToolTip('Your login shell, with HYPERCUBE_MCP_URL / HYPERCUBE_MCP_TOKEN set')
        plain.clicked.connect(lambda: self.choose(None))
        row.addWidget(plain)
        self.agent_buttons['plain'] = plain
        v.addLayout(row)
        self.status = QLabel('')
        self.status.setWordWrap(True)
        v.addWidget(self.status)
        # "not installed" box
        self.missing = QFrame()
        self.missing.setFrameShape(QFrame.StyledPanel)
        mv = QVBoxLayout(self.missing)
        self.missing_lbl = QLabel('')
        self.missing_lbl.setWordWrap(True)
        self.missing_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        mv.addWidget(self.missing_lbl)
        mrow = QHBoxLayout()
        self.type_install_btn = QPushButton('Type the install command in a terminal')
        self.docs_btn = QPushButton('Open install page')
        mrow.addWidget(self.type_install_btn)
        mrow.addWidget(self.docs_btn)
        mrow.addStretch(1)
        mv.addLayout(mrow)
        self.type_install_btn.clicked.connect(self._type_install)
        self.docs_btn.clicked.connect(lambda: QDesktopServices.openUrl(
            QUrl(AGENTS[self._missing_key]['docs'])) if self._missing_key else None)
        self.missing.setVisible(False)
        self._missing_key = None
        v.addWidget(self.missing)
        if WEBENGINE_ERROR:
            warn = QLabel(f'⚠ The terminal needs QtWebEngine, which is not available '
                          f'({WEBENGINE_ERROR}). Install it with <code>pip install PyQtWebEngine</code> '
                          'and restart HyperCube.')
            warn.setWordWrap(True)
            warn.setStyleSheet('color:#f59e0b;')
            v.addWidget(warn)
            for b in self.agent_buttons.values():
                b.setEnabled(False)
        v.addStretch(1)
        self.stack.addWidget(page)
        self.launcher_page = page

    def _build_terminal_page(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        self.term_title = QLabel('')
        bar.addWidget(self.term_title, 1)
        self.restart_btn = QPushButton('Restart')
        self.restart_btn.setToolTip('End this session and start the same agent again')
        self.restart_btn.clicked.connect(lambda: self.choose(self.agent, confirm=True))
        self.launcher_btn = QPushButton('Agents…')
        self.launcher_btn.setToolTip('Back to the agent chooser (this session keeps running '
                                     'until you start another)')
        self.launcher_btn.clicked.connect(lambda: self.stack.setCurrentWidget(self.launcher_page))
        bar.addWidget(self.restart_btn)
        bar.addWidget(self.launcher_btn)
        v.addLayout(bar)
        self.term_holder = QVBoxLayout()
        v.addLayout(self.term_holder, 1)
        self.stack.addWidget(page)
        self.terminal_page = page

    # actions --------------------------------------------------------------------
    def _connection(self):
        tr = self.viewer.start_agent_server()
        return tr.url, tr.token

    def _env(self):
        url, token = self._connection()
        env = dict(os.environ)
        env[hcagent.URL_ENV], env[hcagent.TOKEN_ENV] = url, token
        return env

    def _cwd(self, agent=False):
        """An agent starts in its own empty workspace: it drives HyperCube through
        MCP and needs no file access to the data folder (agent CLIs ask to
        'trust' their starting folder, granting read/edit/execute there). The
        plain terminal opens beside the cube."""
        if agent:
            ws = hcagent.agent_dir() / 'workspace'
            ws.mkdir(exist_ok=True)
            return str(ws)
        p = getattr(self.viewer, 'fits_path', None)
        d = Path(p).parent if p else Path.home()
        return str(d if d.is_dir() else Path.home())

    def _ensure_term(self):
        if self.term is None:
            self.term = TerminalWidget(self)
            self.term_holder.addWidget(self.term)
        return self.term

    def choose(self, key, confirm=False):
        """Start `key` (an AGENTS key) or a plain shell (None)."""
        from PyQt5.QtWidgets import QMessageBox
        if self.term is not None and self.term.alive and (key != self.agent or confirm):
            if QMessageBox.question(self, 'Support', 'End the current terminal session and start '
                                    'a new one?') != QMessageBox.Yes:
                self.stack.setCurrentWidget(self.terminal_page)
                return
        elif self.term is not None and self.term.alive and key == self.agent:
            self.stack.setCurrentWidget(self.terminal_page)       # already running
            return
        self.missing.setVisible(False)
        if key is None:
            self._launch(None, None)
            return
        a = AGENTS[key]
        self.status.setText(f'Looking for <code>{a["exe"]}</code> on your PATH…')

        def found(path):
            if path:
                self.status.setText('')
                self._launch(key, path)
            else:
                self._show_missing(key)
        if self._run_bg is not None:
            self._run_bg(lambda: self._find_cli(a['exe']), found)
        else:
            found(self._find_cli(a['exe']))

    def _launch(self, key, path):
        term = self._ensure_term()
        self.agent = key
        label = AGENTS[key]['label'] if key else 'Terminal'
        url, token = self._connection()
        self.term_title.setText(f'<b>{label}</b> — connected to this HyperCube' if key
                                else '<b>Terminal</b> — your login shell')
        self.stack.setCurrentWidget(self.terminal_page)
        if key:
            term.start(argv=agent_argv(hcagent.shell_line(AGENTS[key]['command'](url, token))),
                       env=self._env(), cwd=self._cwd(agent=True))
        else:
            term.start(env=self._env(), cwd=self._cwd())

    def _show_missing(self, key):
        a = AGENTS[key]
        self._missing_key = key
        self.status.setText('')
        self.missing_lbl.setText(
            f'<b>{a["label"]}</b> was not found on your PATH (checked through your login shell).'
            f'<br>Its official install command is:<br><code>{a["install"]}</code>'
            f'<br><span style="color:#94a3b8">After installing, click {a["label"]} again.</span>')
        self.missing.setVisible(True)

    def _type_install(self):
        key = self._missing_key
        if not key:
            return
        self._launch(None, None)
        self.term.type_after_prompt(AGENTS[key]['install'], enter=False)
        self.term_title.setText(f'<b>Terminal</b> — review the install command for '
                                f'{AGENTS[key]["label"]}, then press Return')

    def shutdown(self):
        if self.term is not None:
            self.term.terminate()

    def reject(self):
        self.shutdown()
        super().reject()

    def closeEvent(self, ev):
        self.shutdown()
        super().closeEvent(ev)
