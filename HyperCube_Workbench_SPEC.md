# Workbench — tabbed tool panel (spec)

Status: **Stages 1–2 built (2026-12-08); Stage 2 awaiting the user's checkpoint.** Build in the numbered
stages and stop at each checkpoint for the user to try it.

Stage 1 outcome: `HyperCube_Workbench.py` (Qt-only `Workbench` / `WorkbenchTabBar`) wraps the
Fit Parameters pane inside `_FitDockPanel`; `test_workbench.py` (offscreen). ⌘J with a tool
tab in front brings Fit Parameters forward first; a second press collapses. `_show_fit_dock`
(menus, D/S/P/G) always lands on Fit Parameters; `_expand_workbench` opens without switching
(for Stage 2's `open_tool`). The status label is refreshed by a 1 s timer, not per mutation
site. A finished cube fit brings Fit Parameters forward but does not expand a collapsed panel.

Stage 2 outcome: `hcwb.ToolHost` (on the viewer as `tool_host`) is the registry and the one
place tools dock / float / dock back / close. A tool's opener calls `tool_host.bring_front(key)`
first and `tool_host.adopt(key, dlg, title)` instead of `dlg.show()`; keys `sky`, `mask`,
`selfsky`, `catalog`. The tool QDialog itself goes into a QScrollArea page (window flags
stripped while docked, restored on close). Closing by tab ✕ or by the floating window's ✕ goes
through the dialog's `reject()`, so each tool's own clean-up (mask preview, catalog ring) still
runs; a closed tool stays a hidden child of the viewer, as a closed dialog did before. "Is it
open?" is now `tool_host.is_open(key)`, never `isVisible()`: a docked tool in a background tab
is not visible. Tear-off: dragging a tool tab more than 30 px off the bar; while the button is
held the new window follows the cursor, and releasing over the tab bar docks it again. The Sky
Layers sub-browsers (survey / archive / catalog) open as PAGES of the Sky Layers panel (a
QStackedWidget; `_sky_embed_browser` / `_sky_show_page`) under a "← Back to Sky Layers" button;
the browser's own Close also goes back, the page stays alive (searches and counts keep running)
and is rebuilt if the cube changed. With the Sky Layers panel closed they still open as windows.
The catalog browser counts every catalog's sources inside the cube FOV in the background
(`hccat.count_in_field`, 8 threads, positions-only VizieR queries, cached per field 7 days).

Stage 3, first tool — **Smart Constraints** (2026-12-08, at the user's request ahead of the
others): key `smart_constraints`. Apply writes the plan through the unchanged
`_apply_smart_constraint_plan` and leaves the panel open; the applied plan is spent (Apply
needs a fresh Preview). Stale rule: Preview records a model fingerprint (`df` as JSON +
redshift, `_smart_constraints_model_sig`); a 1 s check drops the preview as soon as the model
differs, and Apply re-checks before writing. Apply is disabled while editing a single spaxel,
as the toolbar button is. Cancel is now Close.

Stage 3, second tool — **Rectify Bad Fits** (2026-12-08, at the user's request): key `rectify`.
The "Rectify" button runs a pass (`fit_cube(refit=True, …)`, unchanged) and leaves the panel open;
"nothing flagged" is reported in the panel, not a pop-up. Stale rule: the criteria rows hold each
map's values, so a 1 s check fingerprints `df_fit` (identity, length, a column sum) and rebuilds
the maps when it changes — after a pass, a Fit Cube, a loaded fit/session or another cube —
keeping the user's ticks/operators/limits by row label. No fit ⇒ Rectify disabled. After a pass
the Rectify tab is brought back in front (the finished fit otherwise shows Fit Parameters).

## Goal

The tools that are now separate windows (Sky Layers, Mask Spaxels, Self-Sky, Stellar
Templates, Measurement Errors, Target Metadata, Smart Constraints, Rectify, Neighbour
Average, the catalog source table, …) live as tabs in one panel at the lower right of the
main window, under the spectrum. **Fit Parameters** is the first tab of that panel and
must stay the most prominent thing in it.

## Layout

- The vertical divider still separates the cube view (left) from the right column.
- The right column holds the spectrum view and, below it behind an adjustable horizontal
  divider, the **Workbench** — today's Fit Parameters pane, grown a tab bar.
- The bottom-right button that today reads "Fit Parameters" opens / collapses the
  Workbench. Label: **"▲ Workbench · Fit Parameters"** (name confirmed by the user).
  ⌘J / Ctrl+J toggles it and shows the Fit Parameters tab.

## Behaviour (decided by the user)

1. **Opening a tool always docks it as a tab.** If the Workbench is collapsed it expands
   and shows that tab. A tool that is already open is brought to the front, not
   duplicated.
2. **A tool becomes a window only when its tab is dragged out** of the tab bar. A floating
   tool docks again by dragging its handle onto the tab bar, or with its "⇩ Dock" button.
3. Tabs can be **closed** (✕), **reordered** by dragging, and **dragged out** to float.
4. **Simple pop-up dialogs stay pop-ups** when chosen from a menu: manual stretch limits,
   FITS-extension picker, a parameter's value & bounds, spline knots, polynomial degree,
   set centre pixel, confirmations and messages.
5. Floating tools keep the existing window style (`Qt.Tool | WindowStaysOnTopHint`,
   modeless, reference held on the viewer).

## Fit Parameters must not get lost

- **Pinned first tab:** cannot be closed or dragged out; other tabs cannot be moved left
  of it. A small accent marker sets it apart; every other tab is plain.
- **The tab label carries status**, e.g. "Fit Parameters — 3 regions · fitted".
- **The Workbench never switches away from it on its own except to show a tool the user
  just opened.** When a cube fit finishes, or the user draws a region / line (D, S, P,
  G), while another tab is in front, Fit Parameters comes to the front (drawing a model
  component always lands there, as today).

## Which tools become tabs

| Already modeless (re-house) | Modal today (convert to a live panel with Apply) |
|---|---|
| Sky Layers | Stellar Templates (pPXF) |
| Mask Spaxels | Measurement Errors |
| Self-Sky Subtraction | Target Metadata (Source, z, R) |
| Catalog sources (table) | Smart Constraints |
| Survey / Archive / Catalog browsers ¹ | Rectify Bad Fits |
| | Neighbour Average |
| | Edit Spaxel Model |

¹ Wide tables (~900 px). They dock like the others; revisit if they are unusable at the
Workbench's width.

Converting a modal tool means: its effect happens on **Apply**, not on closing; it stays
open, so it must **refresh or show "stale — reload"** when the cube, the model or the fit
changes underneath it (another cube opened, a session loaded, a fit run).

## Implementation notes

- A custom tab container (QTabWidget subclass + QTabBar with movable/closable tabs and
  drag-out detection), not QDockWidget: floating QDockWidgets misbehave on macOS (focus,
  stay-on-top), and Qt 5 cannot reorder tabified docks by dragging.
- Each tool is a QWidget built once; the same widget moves between the tab and its floating
  window (no rebuild, no lost state).
- Registry: `self._tools[name] -> {widget, title, docked, …}`; `open_tool(name)` is the one
  entry point menus and buttons call.
- Remember per tool, in QSettings: tab order, which were floating (and their geometry),
  Workbench height. Restore on start.
- `HyperCube.py` is CRLF; keep it so.

## Stages

1. **Workbench shell.** Tab bar over today's Fit Parameters pane; button renamed; pinned
   tab; ⌘J. Nothing else moves. *Checkpoint:* the app behaves exactly as now.
2. **Re-house the modeless tools** (Sky Layers, Mask Spaxels, Self-Sky, catalog table):
   open-as-tab, auto-expand, close, reorder, drag out / dock back. *Checkpoint:* each tool
   works docked and floating; Fit Parameters comes forward on D/S/P/G and on fit finish.
3. **Convert the modal tools**, one per step, each with Apply and the stale/refresh rule.
   *Checkpoint per tool.*
4. **Persistence and polish:** remembered layout, README section, shortcuts list.
   *Checkpoint:* restart restores the layout.

## Tests

Offscreen GUI scripts per stage: tab open/close/reorder, drag-out/dock-back with synthetic
mouse events, auto-expand from collapsed, Fit Parameters pinning and foregrounding,
modal-to-panel Apply equivalence (same result as the old OK path on a saved session).
