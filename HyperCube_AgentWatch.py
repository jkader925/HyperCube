"""Watching the Support Astronomer work (HyperCube_Agent_SPEC.md, Stage 4).

The agent's tools already act in the live window; this layer makes each step
legible and keeps the user in charge:

* a status-bar BANNER — who is connected and what it is doing right now, in
  plain English, with Pause and the watch speed;
* where it is LOOKING — a cyan dashed box on the spaxel whose spectrum it reads
  (its real selection is the ordinary red box);
* tab FLASHES — a Workbench tab it changed lights up instead of being pulled in
  front of the user's terminal;
* the AGENT LOG tab — every call with its result and time, Undo, Export (a
  replayable journal) and Replay;
* WATCH SPEED — "instant", or "watchable": a ~0.6 s hold after each visible
  step so a person can follow;
* PAUSE — the agent's next call waits until Resume (its current call finishes).

Events arrive from the MCP request threads; everything Qt happens on the GUI
thread through a queued signal.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from PyQt5.QtCore import Qt, QObject, QTimer, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (QComboBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
                             QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QToolBar,
                             QVBoxLayout, QWidget)

import HyperCube_Agent as hca
import HyperCube_AgentTools as hctools

HOLD_S = 0.6            # watchable: pause after each visible step
PAUSE_LIMIT_S = 1800    # a paused call gives up (tool error) after this long
FLASH_COLOUR = QColor('#f59e0b')
TOOL_TABS = {           # which Workbench tab a tool changes -> flash it
    'add_continuum_region': 'fit', 'add_line': 'fit', 'remove_line': 'fit',
    'remove_region': 'fit', 'smart_constraints': 'fit', 'fit_spaxel': 'fit', 'undo': 'fit',
    'set_source': 'fit', 'set_line_parameter': 'fit'}


class _Events(QObject):
    event = pyqtSignal(object)


class AgentWatch(QObject):
    """One per viewer. attach(server) wires the hooks; the banner lives in the
    status bar from then on."""
    changed = pyqtSignal()            # log rows changed

    def __init__(self, viewer):
        super().__init__(viewer)
        self.viewer = viewer
        self.server = None
        self.rows = []                # [{'t0','tool','args','text','state','seconds','result'}]
        self.speed = 'instant'
        self._resume = threading.Event()
        self._resume.set()
        self._events = _Events(self)
        self._events.event.connect(self._on_event, Qt.QueuedConnection)
        self._idle = QTimer(self)
        self._idle.setSingleShot(True)
        self._idle.timeout.connect(self._go_idle)
        self._look_rect = None
        self.banner = Banner(self)
        # Its own full-width strip above the status bar (the status bar is full).
        self.strip = QToolBar('Support Astronomer', viewer)
        self.strip.setObjectName('AgentBanner')
        self.strip.setMovable(False)
        self.strip.setFloatable(False)
        self.strip.setStyleSheet('QToolBar#AgentBanner { background:#101826; border-top:1px solid #1e3a5f;'
                                 ' padding:1px; spacing:0; }')
        self.strip.addWidget(self.banner)
        try:
            viewer.addToolBarBreak(Qt.BottomToolBarArea)              # its own row
            viewer.addToolBar(Qt.BottomToolBarArea, self.strip)
        except Exception:
            pass
        self.strip.setVisible(False)

    # wiring -----------------------------------------------------------------
    def attach(self, server):
        self.server = server
        server.listeners.append(self._events.event.emit)   # any thread -> GUI
        server.before_call = self._before_call
        server.after_call = self._after_call
        self.strip.setVisible(True)
        self.banner.show_idle()

    def detach(self):
        if self.server is not None:
            try:
                self.server.listeners.remove(self._events.event.emit)
            except ValueError:
                pass
            self.server.before_call = self.server.after_call = None
        self.server = None
        self.resume()
        self.strip.setVisible(False)
        self._hide_look()

    # request-thread hooks ------------------------------------------------------
    def _before_call(self, tool, args):
        if not self._resume.is_set():
            if not self._resume.wait(PAUSE_LIMIT_S):
                raise hca.ToolError('The user paused the agent and has not resumed. '
                                    'Ask them whether to continue.')

    def _after_call(self, tool, args, result):
        if self.speed == 'watchable' and tool.visible and not result.is_error:
            time.sleep(HOLD_S)

    # pause ----------------------------------------------------------------------
    @property
    def paused(self):
        return not self._resume.is_set()

    def pause(self):
        self._resume.clear()
        self.banner.refresh()

    def resume(self):
        self._resume.set()
        self.banner.refresh()

    # GUI-thread event handling ----------------------------------------------------
    def client_name(self):
        c = self.server.clients[-1] if self.server is not None and self.server.clients else None
        if not c:
            return 'Agent'
        n = str(c.get('name') or 'agent')
        return {'claude-code': 'Claude Code', 'codex-mcp-client': 'Codex',
                'codex': 'Codex'}.get(n, n)

    def _on_event(self, ev):
        kind = ev.get('kind')
        if kind == 'connect':
            self.banner.show_idle()
            return
        tool, args = ev.get('tool', ''), ev.get('args') or {}
        if kind == 'start':
            row = {'t0': time.time(), 'call': ev.get('call'), 'tool': tool, 'args': args,
                   'text': hctools.describe(tool, args), 'state': 'running', 'seconds': None,
                   'result': ''}
            self.rows.append(row)
            self.banner.show_doing(row['text'], waiting=self.paused)
            self._idle.stop()
            if tool in ('get_spectrum', 'get_fit_table') and args.get('x') is not None \
                    and args.get('y') is not None:
                self._show_look(int(args['x']), int(args['y']))
            self.changed.emit()
        elif kind == 'end':
            row = next((r for r in reversed(self.rows) if r.get('call') == ev.get('call')), None)
            if row is not None:
                row['state'] = 'error' if ev.get('error') else 'ok'
                row['seconds'] = ev.get('seconds')
                row['result'] = ev.get('summary', '')
                row['jidx'] = ev.get('journal_index')
            if not ev.get('error') and TOOL_TABS.get(tool) == 'fit':
                self._flash_fit_tab()
            self._idle.start(2500)
            self.changed.emit()

    def _go_idle(self):
        self.banner.show_idle()
        self._hide_look()

    # where the agent is looking -------------------------------------------------------
    def _show_look(self, x, y):
        v = self.viewer
        ax = getattr(v, "ax", None)
        if ax is None:
            return
        try:
            from matplotlib.patches import Rectangle
            if self._look_rect is None or self._look_rect.axes is not ax:
                self._look_rect = Rectangle((0, 0), 1, 1, fill=False, ec='#22d3ee', lw=1.8,
                                            ls=(0, (3, 2)), zorder=30)
                ax.add_patch(self._look_rect)
            v._place_spaxel_box(self._look_rect, x, y)
            self._look_rect.set_visible(True)
            v.canvas.draw_idle()
        except Exception as e:
            print(f'Agent look marker: {e!r}')
            self._look_rect = None

    def _hide_look(self):
        if self._look_rect is not None:
            try:
                self._look_rect.set_visible(False)
                self.viewer.canvas.draw_idle()
            except Exception:
                self._look_rect = None

    # tab flash -------------------------------------------------------------------------
    def _flash_fit_tab(self):
        wb = getattr(self.viewer, 'workbench', None)
        if wb is None or wb.pinned_is_current():
            return
        i = wb.indexOf(wb.pinned_widget())
        if i < 0:
            return
        bar = wb.tabBar()
        bar.setTabTextColor(i, FLASH_COLOUR)
        QTimer.singleShot(1800, lambda: _safe(lambda: bar.setTabTextColor(i, QColor())))

    # log tab -------------------------------------------------------------------------
    def open_log(self):
        host = self.viewer.tool_host
        if host.bring_front('agent_log'):
            return
        host.adopt('agent_log', AgentLogPanel(self), 'Agent Log')

    # export / replay ---------------------------------------------------------------------
    def replayable(self):
        """The journal as a script: successful, not-undone state changes in order."""
        j = self.server.journal if self.server else []
        return [{'tool': e['tool'], 'args': e['args']} for e in j
                if e.get('ok') and not e.get('undone') and e['tool'] not in ('undo',)]

    def replay(self, steps, progress=None):
        """Run journal steps through this HyperCube's own tools (no agent). A
        cube fit is waited for before the next step. Stops at the first error."""
        import HyperCube_AgentTools as at
        from PyQt5.QtWidgets import QApplication
        for i, st in enumerate(steps):
            if progress:
                progress(i, st)
            r = self.server.call_tool(st['tool'], st.get('args') or {})
            if r.is_error:
                return f'Stopped at step {i + 1} ({st["tool"]}): {r.content[0].get("text", "")}'
            if st['tool'] == 'fit_cube':
                while at._busy():
                    QApplication.processEvents()
                    time.sleep(0.05)
        return f'Replayed {len(steps)} step(s).'


def _safe(fn):
    try:
        fn()
    except RuntimeError:
        pass


class Banner(QWidget):
    """Status-bar strip: '🤖 Claude Code · fitting (73, 59)…  [Pause] [Instant ▾] [Log]'."""

    def __init__(self, watch):
        super().__init__()
        self.watch = watch
        from PyQt5.QtWidgets import QSizePolicy
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        h = QHBoxLayout(self)
        h.setContentsMargins(8, 0, 4, 0)
        h.setSpacing(6)
        self.label = QLabel('')
        self.label.setStyleSheet('color:#cbd5e1;')
        self.label.setMinimumWidth(360)
        h.addWidget(self.label, 1)
        self.pause_btn = QPushButton('Pause')
        self.pause_btn.setToolTip('Hold the agent: its next step waits until you resume '
                                  '(the step in progress finishes)')
        self.pause_btn.clicked.connect(self._toggle_pause)
        self.speed = QComboBox()
        self.speed.addItems(['Instant', 'Watchable'])
        self.speed.setMinimumWidth(110)
        self.speed.setToolTip('Watchable holds ~0.6 s after each visible step so you can follow')
        self.speed.currentTextChanged.connect(lambda t: setattr(watch, 'speed', t.lower()))
        self.log_btn = QPushButton('Log')
        self.log_btn.setToolTip('Every agent step, with Undo, Export and Replay')
        self.log_btn.clicked.connect(watch.open_log)
        for w in (self.pause_btn, self.speed, self.log_btn):
            w.setFixedHeight(20)
            h.addWidget(w)
        self._text = ''

    def _toggle_pause(self):
        if self.watch.paused:
            self.watch.resume()
        else:
            self.watch.pause()

    def show_idle(self):
        self._set(f'🤖 {self.watch.client_name()} connected' if self.watch.server and
                  self.watch.server.clients else '🤖 Agent server on — no agent connected yet', busy=False)

    def show_doing(self, text, waiting=False):
        self._set(f'🤖 {self.watch.client_name()} · {text}…' + ('  (paused — waiting for you)'
                                                                 if waiting else ''), busy=True)

    def _set(self, text, busy):
        self._text = text
        self.label.setStyleSheet('color:#fbbf24;' if busy else 'color:#94a3b8;')
        self.refresh()

    def refresh(self):
        paused = self.watch.paused
        self.pause_btn.setText('Resume' if paused else 'Pause')
        self.pause_btn.setStyleSheet('background:#7c2d12;color:#fde68a;' if paused else '')
        self.label.setText(self._text + ('' if not paused or 'paused' in self._text
                                         else '  — PAUSED'))


class AgentLogPanel(QDialog):
    COLS = ['Time', 'Step', 'Tool', 'Result', 's']

    def __init__(self, watch):
        super().__init__(watch.viewer)
        self.watch = watch
        self.setWindowTitle('Agent Log')
        v = QVBoxLayout(self)
        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.Stretch)
        v.addWidget(self.table, 1)
        row = QHBoxLayout()
        self.undo_btn = QPushButton('Undo last change')
        self.undo_btn.clicked.connect(self._undo)
        self.export_btn = QPushButton('Export journal…')
        self.export_btn.clicked.connect(self._export)
        self.replay_btn = QPushButton('Replay journal…')
        self.replay_btn.clicked.connect(self._replay)
        self.status = QLabel('')
        self.status.setStyleSheet('color:#94a3b8;')
        for w in (self.undo_btn, self.export_btn, self.replay_btn):
            row.addWidget(w)
        row.addWidget(self.status, 1)
        v.addLayout(row)
        watch.changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        rows = self.watch.rows[-500:]
        self.table.setRowCount(len(rows))
        colours = {'running': '#fbbf24', 'ok': '#4ade80', 'error': '#f87171', 'undone': '#64748b'}
        j = self.watch.server.journal if self.watch.server else []
        for i, r in enumerate(rows):
            k = r.get('jidx')
            undone = k is not None and k < len(j) and j[k].get('undone')
            state = 'undone' if undone else r['state']
            cells = [time.strftime('%H:%M:%S', time.localtime(r['t0'])), r['text'], r['tool'],
                     {'running': '…', 'error': '✗ ', 'undone': '↶ undone · '}.get(state, '✓ ')
                     + (r.get('result') or '')[:200],
                     f'{r["seconds"]:.1f}' if r.get('seconds') is not None else '']
            for c, val in enumerate(cells):
                it = QTableWidgetItem(val)
                if c == 3:
                    it.setForeground(QColor(colours.get(state, '#e2e8f0')))
                    it.setToolTip(r.get('result') or '')
                elif undone:
                    it.setForeground(QColor(colours['undone']))
                    f = it.font(); f.setStrikeOut(True); it.setFont(f)
                self.table.setItem(i, c, it)
        self.table.scrollToBottom()
        u = hctools.can_undo()
        self.undo_btn.setEnabled(bool(u))
        self.undo_btn.setToolTip(f'Undo: {u[-1]}' if u else 'Nothing to undo')

    def _undo(self):
        if self.watch.server is not None and hctools._busy():
            self.status.setText('A cube fit is running — undo when it finishes.')
            return
        try:
            self.status.setText(hctools.undo_last(self.watch.server, self.watch.viewer, by='user'))
        except hca.ToolError as e:
            self.status.setText(str(e))
        self.refresh()

    def _export(self):
        steps = self.watch.replayable()
        if not steps:
            self.status.setText('Nothing to export yet.')
            return
        base = Path(getattr(self.watch.viewer, 'fits_path', '') or 'hypercube')
        path, _ = QFileDialog.getSaveFileName(self, 'Export agent journal',
                                              str(base.with_name(base.stem + '_agent_journal.json')),
                                              'Agent journal (*.json)')
        if not path:
            return
        Path(path).write_text(json.dumps({'hypercube_agent_journal': 1,
                                          'cube': str(base), 'steps': steps}, indent=1, default=str))
        self.status.setText(f'Exported {len(steps)} step(s) to {Path(path).name}')

    def _replay(self):
        path, _ = QFileDialog.getOpenFileName(self, 'Replay agent journal', '', 'Agent journal (*.json)')
        if not path:
            return
        try:
            steps = json.loads(Path(path).read_text())['steps']
        except Exception as e:
            self.status.setText(f'Not an agent journal: {e}')
            return
        if QMessageBox.question(self, 'Replay', f'Run {len(steps)} step(s) from {Path(path).name} '
                                'on the cube that is open now? Steps that need consent will ask.') \
                != QMessageBox.Yes:
            return
        self.status.setText(self.watch.replay(
            steps, progress=lambda i, st: self.status.setText(f'Step {i + 1}/{len(steps)}: {st["tool"]}')))
