"""Workbench — the tabbed tool panel under the spectrum (SPEC: HyperCube_Workbench_SPEC.md).

A QTabWidget whose first tab is Fit Parameters, pinned: it cannot be closed or
dragged out, and no other tab may sit left of it. Tools join as further tabs
through `ToolHost.adopt`; a tool tab dragged off the bar becomes a floating
window, which docks again from its grip (dragged onto the tab bar) or its
"⇩ Dock" button. The same tool widget moves between tab and window — it is
never rebuilt, so no state is lost.

Qt only — nothing here knows about cubes or fits.
"""

from PyQt5.QtCore import QEvent, QObject, QPoint, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QCursor, QIcon, QMouseEvent, QPainter, QPixmap
from PyQt5.QtWidgets import (QDialog, QFrame, QHBoxLayout, QLabel, QPushButton,
                             QScrollArea, QTabBar, QTabWidget, QVBoxLayout,
                             QWidget)

ACCENT = '#f0a030'   # the theme's orange; legible on dark and light
PINNED_KEY = 'fit_params'
DETACH_MARGIN = 30   # px beyond the tab bar a drag must travel to tear a tab off


def _accent_icon(px=10):
    """A small filled dot: the pinned tab's marker (every other tab is plain)."""
    pm = QPixmap(px, px)
    pm.fill(Qt.transparent)
    qp = QPainter(pm)
    qp.setRenderHint(QPainter.Antialiasing)
    qp.setPen(Qt.NoPen)
    qp.setBrush(QColor(ACCENT))
    qp.drawEllipse(1, 1, px - 2, px - 2)
    qp.end()
    return QIcon(pm)


class WorkbenchTabBar(QTabBar):
    """Movable, closable tabs with index 0 pinned, and tear-off.

    The pinned tab cannot be picked up (movability is switched off while it is
    pressed) and any drag that ends with another tab left of it is undone.
    Dragging any other tab more than DETACH_MARGIN px off the bar ends Qt's
    reorder drag and emits `detachRequested(page, globalPos)`; while the button
    stays down the bar keeps the mouse grab and reports `detachDragMoved` /
    `detachDragReleased`, so the new window can follow the cursor.
    """

    detachRequested = pyqtSignal(object, QPoint)
    detachDragMoved = pyqtSignal(QPoint)
    detachDragReleased = pyqtSignal(QPoint)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMovable(True)
        self.setTabsClosable(True)
        self.setExpanding(False)
        self.setElideMode(Qt.ElideRight)
        self.setUsesScrollButtons(True)
        self.setDocumentMode(True)
        self._pinned_widget = None   # set by Workbench; identifies the pinned tab
        self._press_page = None      # page whose tab is being dragged
        self._press_pos = None
        self._detached = False       # torn off during the current press
        # tabMoved -> _keep_pinned_first is connected by Workbench AFTER
        # setTabBar, so QTabWidget has already reordered its pages when it runs.

    def _page_at(self, idx):
        tw = self.parent()
        return tw.widget(idx) if isinstance(tw, QTabWidget) and idx >= 0 else None

    def mousePressEvent(self, ev):
        idx = self.tabAt(ev.pos())
        # Qt reads `movable` at press time: disable it for the pinned tab so it
        # can never be dragged, re-enable for every other tab.
        self.setMovable(idx != 0)
        self._detached = False
        page = self._page_at(idx)
        self._press_page = page if (ev.button() == Qt.LeftButton and idx > 0
                                    and page is not self._pinned_widget) else None
        self._press_pos = ev.pos()
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        if self._detached:
            self.detachDragMoved.emit(ev.globalPos())
            return
        if (self._press_page is not None and ev.buttons() & Qt.LeftButton
                and not self.rect().adjusted(-DETACH_MARGIN, -DETACH_MARGIN,
                                             DETACH_MARGIN, DETACH_MARGIN).contains(ev.pos())):
            # End Qt's reorder drag cleanly before the tab leaves the bar.
            super().mouseReleaseEvent(QMouseEvent(QEvent.MouseButtonRelease, self._press_pos,
                                                  Qt.LeftButton, Qt.NoButton, Qt.NoModifier))
            self.setMovable(True)
            self._keep_pinned_first()
            self._detached = True
            page, self._press_page = self._press_page, None
            self.detachRequested.emit(page, ev.globalPos())
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self._detached:
            self._detached = False
            self.detachDragReleased.emit(ev.globalPos())
            return
        self._press_page = None
        super().mouseReleaseEvent(ev)
        self.setMovable(True)
        self._keep_pinned_first()

    def _keep_pinned_first(self, *_):
        tw = self.parent()
        if not isinstance(tw, QTabWidget) or self._pinned_widget is None:
            return
        i = tw.indexOf(self._pinned_widget)
        if i > 0:
            # Not signal-blocked: QTabWidget must see this move to keep its
            # page stack in step with the bar. Re-entry finds i == 0 and stops.
            self.moveTab(i, 0)


class Workbench(QTabWidget):
    """The Workbench: Fit Parameters pinned first, tools as further tabs."""

    toolCloseRequested = pyqtSignal(str)   # tool key of a (non-pinned) tab ✕

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('Workbench')
        self._bar = WorkbenchTabBar(self)
        self.setTabBar(self._bar)
        self._bar.tabMoved.connect(self._bar._keep_pinned_first)
        self.setDocumentMode(True)
        self._keys = {}            # page widget -> tool key
        self._pinned = None
        self.tabCloseRequested.connect(self._on_close_requested)

    # ── pinned Fit Parameters tab ───────────────────────────────────────────
    def set_pinned(self, widget, title='Fit Parameters'):
        self._pinned = widget
        self._bar._pinned_widget = widget
        self._keys[widget] = PINNED_KEY
        self.insertTab(0, widget, _accent_icon(), title)
        # No ✕ on the pinned tab (either side, whichever the style uses).
        for side in (QTabBar.LeftSide, QTabBar.RightSide):
            if self._bar.tabButton(0, side) is not None:
                self._bar.tabButton(0, side).hide()
                self._bar.setTabButton(0, side, None)
        self._bar.setTabToolTip(0, 'Fit Parameters (always first; ⌘J / Ctrl+J)')
        self.setCurrentIndex(0)

    def pinned_widget(self):
        return self._pinned

    def set_pinned_title(self, text):
        i = self.indexOf(self._pinned) if self._pinned is not None else -1
        if i >= 0 and self.tabText(i) != text:
            self.setTabText(i, text)

    def show_pinned(self):
        if self._pinned is not None:
            self.setCurrentWidget(self._pinned)

    def pinned_is_current(self):
        return self._pinned is not None and self.currentWidget() is self._pinned

    # ── tool tabs ───────────────────────────────────────────────────────────
    def add_tool(self, key, widget, title):
        self._keys[widget] = key
        i = self.addTab(widget, title)
        self._bar.setTabToolTip(i, f'{title} — drag off the bar to float it')
        self.setCurrentIndex(i)
        return i

    def key_of(self, widget):
        return self._keys.get(widget)

    def take_tool(self, widget):
        i = self.indexOf(widget)
        if i >= 0 and widget is not self._pinned:
            self.removeTab(i)
            self._keys.pop(widget, None)
            return True
        return False

    def tab_bar_global_rect(self):
        """The tab-bar strip (full Workbench width) in global coordinates: the
        drop target for docking a floating tool."""
        tl = self.mapToGlobal(QPoint(0, 0))
        h = max(self._bar.height(), 24)
        return self.rect().translated(tl).adjusted(0, 0, 0, h - self.height())

    def _on_close_requested(self, index):
        w = self.widget(index)
        if w is None or w is self._pinned:
            return
        self.toolCloseRequested.emit(self._keys.get(w, ''))


class _Grip(QLabel):
    """Drag handle of a floating tool: moves the window; dropped onto the
    Workbench tab bar, docks it."""

    def __init__(self, text, win):
        super().__init__(text)
        self._win = win
        self._off = None
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip('Drag to move — drop on the Workbench tab bar to dock')

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._off = ev.globalPos() - self._win.frameGeometry().topLeft()
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, ev):
        if self._off is not None:
            self._win.move(ev.globalPos() - self._off)

    def mouseReleaseEvent(self, ev):
        if self._off is not None:
            self._off = None
            self.setCursor(Qt.OpenHandCursor)
            self._win.gripReleased.emit(ev.globalPos())


class FloatingTool(QWidget):
    """A tool torn off the Workbench: the app's floating-tool window style
    (Qt.Tool | WindowStaysOnTopHint, modeless, shown without activating)."""

    dockRequested = pyqtSignal()
    closeRequested = pyqtSignal()
    gripReleased = pyqtSignal(QPoint)

    def __init__(self, title, page, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.Tool | Qt.WindowStaysOnTopHint | Qt.CustomizeWindowHint |
                            Qt.WindowTitleHint | Qt.WindowCloseButtonHint)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setWindowTitle(title)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(2)
        head = QFrame()
        hl = QHBoxLayout(head)
        hl.setContentsMargins(4, 0, 0, 0)
        self.grip = _Grip(f'⠿  {title}', self)
        self.grip.setStyleSheet('color: #8b95a8;')
        hl.addWidget(self.grip, 1)
        self.dock_btn = QPushButton('⇩ Dock')
        self.dock_btn.setToolTip('Put this tool back in the Workbench')
        self.dock_btn.clicked.connect(self.dockRequested.emit)
        hl.addWidget(self.dock_btn)
        lay.addWidget(head)
        self.page = page
        lay.addWidget(page, 1)
        self._closing_by_host = False

    def closeEvent(self, ev):
        if not self._closing_by_host:
            self.closeRequested.emit()
        ev.accept()


class ToolHost(QObject):
    """Registry of Workbench tools — `self._tools[key] -> {tool, page, title,
    float}` — and the one place they dock, float, dock back and close.

    `adopt(key, tool, title)` docks a built tool as a tab (expanding the
    Workbench) or, when `key` is already open, brings it to the front.
    `bring_front(key)` is what a tool's opener calls first so it is never
    duplicated. Closing (tab ✕, the floating window's ✕, or the tool's own
    close / accept / Esc) unregisters it; a QDialog tool is closed through
    `reject()` so its own finished/rejected clean-up still runs. A closed tool
    is hidden and kept as a child of the main window, exactly as a closed
    dialog was before, so code still holding a reference stays valid.
    """

    toolOpened = pyqtSignal(str)
    toolClosed = pyqtSignal(str)

    def __init__(self, main_window, workbench, expand):
        super().__init__(main_window)
        self._main = main_window
        self.workbench = workbench
        self._expand = expand       # callable: open the Workbench if collapsed
        self._tools = {}
        self._closing = set()
        self._drag = None           # (key, offset) while a torn-off tab follows the cursor
        workbench.toolCloseRequested.connect(self.request_close)
        bar = workbench.tabBar()
        bar.detachRequested.connect(self._on_detach)
        bar.detachDragMoved.connect(self._on_detach_move)
        bar.detachDragReleased.connect(self._on_detach_release)

    # ── queries ─────────────────────────────────────────────────────────────
    def is_open(self, key):
        return key in self._tools

    def is_floating(self, key):
        e = self._tools.get(key)
        return bool(e and e['float'] is not None)

    def tool(self, key):
        e = self._tools.get(key)
        return e['tool'] if e else None

    def keys(self):
        return list(self._tools)

    # ── open / bring to front ───────────────────────────────────────────────
    def bring_front(self, key):
        """Show an open tool (expanding the Workbench / raising its window).
        Returns False if `key` is not open."""
        e = self._tools.get(key)
        if e is None:
            return False
        if e['float'] is not None:
            e['float'].show()
            e['float'].raise_()
        else:
            self._expand()
            self.workbench.setCurrentWidget(e['page'])
        return True

    def adopt(self, key, tool, title):
        if self.bring_front(key):
            return tool
        flags = tool.windowFlags()
        page = QScrollArea()
        page.setWidgetResizable(True)
        page.setFrameShape(QFrame.NoFrame)
        page.setWidget(tool)              # reparents into the viewport
        tool.setWindowFlags(Qt.Widget)
        tool.show()
        e = dict(tool=tool, page=page, title=title, float=None, flags=flags)
        self._tools[key] = e
        tool.installEventFilter(self)
        if isinstance(tool, QDialog):
            tool.finished.connect(self._finished_slot(key, tool))
        self._expand()
        self.workbench.add_tool(key, page, title)
        self.toolOpened.emit(key)
        return tool

    def _finished_slot(self, key, tool):
        def _slot(*_):
            e = self._tools.get(key)
            if e is not None and e['tool'] is tool:
                self._finish_close(key)
        e = self._tools[key]
        e['finished_slot'] = _slot
        return _slot

    # ── close ───────────────────────────────────────────────────────────────
    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Close:
            for k, e in list(self._tools.items()):
                if e['tool'] is obj and k not in self._closing:
                    QTimer.singleShot(0, lambda k=k: self.request_close(k))
                    break
        return False

    def request_close(self, key):
        e = self._tools.get(key)
        if e is None or key in self._closing:
            return
        tool = e['tool']
        if isinstance(tool, QDialog):
            self._closing.add(key)
            try:
                tool.reject()             # runs the tool's own clean-up; finished -> _finish_close
            finally:
                self._closing.discard(key)
            if key in self._tools:        # a reject() override that did not finish
                self._finish_close(key)
        else:
            self._finish_close(key)

    def _finish_close(self, key):
        e = self._tools.pop(key, None)
        if e is None:
            return
        tool, page = e['tool'], e['page']
        tool.removeEventFilter(self)
        if e.get('finished_slot') is not None:
            try:
                tool.finished.disconnect(e['finished_slot'])
            except TypeError:
                pass
        if e['float'] is not None:
            e['float']._closing_by_host = True
            e['float'].hide()
            e['float'].deleteLater()
        else:
            self.workbench.take_tool(page)
        page.takeWidget()
        tool.hide()
        tool.setParent(self._main, e['flags'])   # as a closed dialog was: hidden child
        tool.hide()
        page.deleteLater()
        if self.workbench.count() and self.workbench.currentIndex() < 0:
            self.workbench.show_pinned()
        self.toolClosed.emit(key)

    # ── float / dock ────────────────────────────────────────────────────────
    def float_tool(self, key, global_pos=None):
        e = self._tools.get(key)
        if e is None or e['float'] is not None:
            return
        page = e['page']
        size = page.size()
        self.workbench.take_tool(page)
        win = FloatingTool(e['title'], page, self._main)
        win.dockRequested.connect(lambda: self.dock_tool(key))
        win.closeRequested.connect(lambda: self.request_close(key))
        win.gripReleased.connect(lambda p: self._maybe_dock_at(key, p))
        e['float'] = win
        page.show()
        hint = e['tool'].sizeHint()
        win.resize(max(size.width(), hint.width() + 24, 360),
                   max(min(hint.height() + 60, 900), size.height(), 240))
        if global_pos is not None:
            win.move(global_pos - QPoint(40, 12))
        win.show()
        win.raise_()

    def dock_tool(self, key):
        e = self._tools.get(key)
        if e is None or e['float'] is None:
            return
        win, page = e['float'], e['page']
        e['float'] = None
        win.layout().removeWidget(page)
        win._closing_by_host = True
        win.hide()
        win.deleteLater()
        self._expand()
        self.workbench.add_tool(key, page, e['title'])
        page.show()

    def _maybe_dock_at(self, key, global_pos):
        if self.workbench.isVisible() and self.workbench.tab_bar_global_rect().contains(global_pos):
            self.dock_tool(key)

    def _on_detach(self, page, global_pos):
        key = self.workbench.key_of(page)
        if not key or key not in self._tools:
            return
        self.float_tool(key, global_pos)
        self._drag = key

    def _on_detach_move(self, global_pos):
        e = self._tools.get(self._drag) if self._drag else None
        if e is not None and e['float'] is not None:
            e['float'].move(global_pos - QPoint(40, 12))

    def _on_detach_release(self, global_pos):
        key, self._drag = self._drag, None
        if key:
            self._maybe_dock_at(key, global_pos)   # dropped straight back on the bar
