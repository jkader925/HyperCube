# Support Astronomer — an AI agent that drives HyperCube

**Status: Stages 0–4 complete (2026-12-09); Stage 5 (acceptance) next. Stop at each checkpoint.**

## Context

The user wants an AI agent with deep knowledge of both astrophysics and HyperCube, which:
- drives the GUI on request ("fit Hα+[N II] with an outflow component and tell me if
  the outflow is real");
- lives in a Workbench tab;
- can be watched in real time while it works.

Name: **Support Astronomer** (tab label "Support"). At Keck and ESO, that is the person
beside the observer who knows the instrument, drives it when asked, and warns before
something silly happens.

Decisions taken in discussion (2026-12-09):

1. **Route B — the tab is a real terminal.** It runs the user's login shell, and the user
   can use it as an ordinary terminal. A launcher with one button per agent CLI sits over
   the hidden terminal:
   - **Claude Code** → types `claude`; **Codex** → types `codex`; **Gemini CLI**;
     **Plain terminal**.
   - If the CLI is found, the terminal appears and shows the CLI starting.
   - If it is not found, HyperCube says so and offers the official install command. That
     command is *typed* into the terminal for the user to review and run, never run
     silently.

   **HyperCube never ships, bundles or modifies an agent CLI.** It launches a program the
   user installed, under the user's own account. Sign-in (`/login`, browser OAuth,
   subscription or API key) is entirely that CLI's business. This is why route B has no
   redistribution or licensing exposure.
2. **The agent drives HyperCube through MCP tools that act on HyperCube's STATE, not its
   widgets.** For example `add_line(6562.8, components=2)`, never "click row 3". The tools
   go through the same functions the buttons call, so the GUI updates visibly anyway, and a
   layout change does not break the agent.
3. **Watching is a first-class feature (Stage 4).** Tool calls run in the live GUI, so the
   user sees every change while the CLI narrates in the terminal. On top of that:
   - the cursor and panels follow the agent;
   - an activity banner and log;
   - watch speed (instant / watchable);
   - pause / take the wheel, with HyperCube-side confirmation gates.
4. **Knowledge travels with the server, not with a developer document.** `CLAUDE.md` is a
   private developer log (excluded from git) and is never shipped. The agent gets:
   - **MCP `instructions`**: a short orientation sent on connect;
   - **`AGENT_GUIDE.md`** (tracked, user-facing) as an MCP resource: conventions, workflows,
     how to read the diagnostics, pitfalls;
   - **live state** via `get_state`;
   - **vetted logic as tools** (Smart Constraints, LSF, NED, coverage) rather than numbers
     recalled from the model's memory.

   Any MCP client gets the same knowledge, including Claude Desktop or a user's own
   terminal outside HyperCube (route A).

## Architecture

### `HyperCube_Agent.py` — Qt-free core (stdlib only; no `mcp` SDK dependency)

- **`Tool`**: name, description, JSON-Schema `input_schema`, handler, and flags:
  - `readonly` (MCP `annotations.readOnlyHint`);
  - `confirm` (HyperCube asks the user before running; Stage 2);
  - `visible` (changes the GUI; used by the watch layer).
- **`ToolResult`**: a list of MCP content blocks (text / PNG image), plus `is_error`.
  Helpers: `text()`, `image_png()`, `json_text()`.
- **`McpServer`**: JSON-RPC 2.0 dispatch for `initialize`, `notifications/*`, `ping`,
  `tools/list`, `tools/call`, `resources/list`, `resources/read`.
  - It echoes the client's `protocolVersion`, since the subset implemented here has not
    changed across MCP revisions.
  - A tool that raises becomes `isError: true` with the message. A protocol error is a
    JSON-RPC error. The server never crashes the GUI.
- **Transport: MCP Streamable HTTP** on `127.0.0.1` with a random port.
  - It accepts a single POST endpoint at `/mcp` and replies `application/json` (no SSE
    stream; GET → 405, which the spec permits).
  - **Bearer token required** (random per HyperCube session), and the `Origin` header is
    checked: a local web page must not be able to drive the user's GUI (DNS rebinding).
  - It runs in a daemon thread (`ThreadingHTTPServer`).
- **stdio bridge** `hypercube_mcp_bridge.py`: stdio ⇄ HTTP, stdlib only, for clients that
  only speak stdio. It reads URL and token from `HYPERCUBE_MCP_URL` / `HYPERCUBE_MCP_TOKEN`
  or from the connection file.
- **Connection file** `~/.hypercube/agent/connection.json` (mode 0600): url, token, pid.
  Removed on stop. Lets route-A clients find a running HyperCube.
- **Launch configuration per launch**, never editing the user's global CLI config:
  - Claude Code: `claude --mcp-config <file>`, a JSON file in the session directory;
  - Codex: `codex -c mcp_servers.hypercube.command=… -c …args=[…]` via the stdio bridge.

  Both are verified in Stage 0.
- **CLI detection through the login shell**: `$SHELL -l -c 'command -v claude'`. A Finder-
  or Dock-launched app does not inherit the shell PATH (npm global bin, `~/.local/bin`,
  Homebrew), so `shutil.which` alone gives false "not installed".
- **Main-thread marshalling is injected**: `McpServer(call_on_gui=fn)`. The core never
  imports Qt; the GUI supplies a function that runs a callable on the Qt thread and returns
  its value (with a timeout).

### `HyperCube_AgentTools.py` — the tool set (talks to the viewer)

- **Module globals:** the GUI's globals (`FITS_DATA`, …) are read through
  `sys.modules[type(viewer).__module__]`, because HyperCube usually runs as `__main__`.
  `import HyperCube` from another module would load a second, empty copy.
- **Stage 1 (read-only):**
  - `get_state`: cube, shape, λ range and unit, z, name, BUNIT, noise source, current
    spaxel, model lines/regions, fit status, self-sky, sky layers, open tools;
  - `get_header`: keys or a pattern, per extension;
  - `get_spectrum`: x, y, λ window; numeric summary, PNG, optional decimated values; the
    fitted model drawn if a fit row exists;
  - `list_maps` / `get_map`: white light, channel map, any fitted map; PNG + stats;
  - `list_lines`: LineLibrary at the current z, observed frame, in the cube's unit;
  - `get_fit_table`: selected columns, one spaxel or a summary;
  - `get_screenshot`: the window, the cube view or the spectrum view; "see what the user
    sees".
- **Stage 2 (actions):**
  - `set_source` (name, z, or resolve via NED);
  - `select_spaxel`;
  - `set_continuum_region` / `add_line` / `remove_*`;
  - `smart_constraints`;
  - `fit_spaxel`; `fit_cube` (confirm, long-running, progress);
  - `rectify`, `mask_spaxels`, `self_sky` (confirm);
  - `save_fit` / `save_session` (confirm on overwrite).

  Writing into the FITS file is never exposed to the agent.

### `AGENT_GUIDE.md` (tracked, shipped)

A user-facing distillation, about 5% of `CLAUDE.md`, covering operating rather than
building:
- units (σ in km/s; λ in the cube's `CUNIT3`; air ≤ 1.1 µm, vacuum beyond);
- reading a fit (`rchisq_w`, not `rchisq`; `noise_source`; `*_std` are propagated
  measurement errors; parameters at bounds);
- workflows (orient → z → lines → Smart Constraints → single-spaxel test → gate → cube fit
  → Rectify → maps);
- pitfalls (the S/N gate passes noise; σ → 0 collapse; sky residuals; a model-fixed ratio is
  not a measurement);
- etiquette (show the user; ask before long or irreversible steps; say when unsure).

No private science, paths or unpublished results.

### Terminal tab (Stage 3)

- Workbench tool key `support`: launcher page, then the terminal page.
- Terminal: a pty running `$SHELL -l` with `HYPERCUBE_MCP_URL`/`_TOKEN` in its environment
  (stdlib `pty` on macOS/Linux; `pywinpty` on Windows).
- Emulator — **DECIDED (user, 2026-12-09): (a) xterm.js in QtWebEngine.** Options were:
  - **(a)** xterm.js in a QtWebEngine view, as VS Code does. Full colour, mouse and redraw
    support, which full-screen agent TUIs need. Cost: `PyQtWebEngine` (~100 MB), not
    currently in the env.
  - **(b)** `pyte` (pure Python VT emulator) painted in a QWidget. Small, but weaker on
    the escape sequences these TUIs use.

### Watching (Stage 4)

- Every tool call posts an activity event: start, args, end, result summary. From it:
  - a banner in the status bar ("🤖 fitting spaxel (12, 30)");
  - a highlight on what changed;
  - the spaxel cursor moving to where the agent is looking;
  - the relevant Workbench tab brought forward.
- **Activity log tab**: call, args, result, time, Undo (when the tool supports it).
  Exportable as a replayable script: the reproducibility journal.
- **Watch speed**: instant / watchable (~0.5 s hold after each visible step).
- **Pause**: tool calls wait. **Take the wheel**: the user's input during an agent action
  queues briefly instead of racing it.
- **Confirmation gates** are HyperCube dialogs; the agent's call waits for the answer, and
  a refusal returns as a tool error the agent can explain.

## Stages

- **Stage 0 — probe.**
  - Dependencies.
  - Installed CLIs and their per-launch MCP flags.
  - Whether each CLI accepts an `application/json` Streamable-HTTP server, and the stdio
    bridge.

  **Checkpoint:** a table of what works.
- **Stage 1 — server + read-only tools + guide (route A).** `HyperCube_Agent.py`,
  `HyperCube_AgentTools.py` (Stage-1 tools), `AGENT_GUIDE.md`, `hypercube_mcp_bridge.py`,
  and a **Support: "Agent server…"** dialog. The dialog starts and stops the server and
  shows the URL plus copyable `claude` / `codex` commands. Offline tests (protocol,
  auth, Origin, errors, GUI marshalling, each tool on a synthetic cube).
  **Checkpoint:** from an outside terminal, Claude Code connected to a running HyperCube
  describes the loaded cube and its brightest line correctly from the tools alone.
- **Stage 2 — action tools + confirmation gates + journal.** **Checkpoint:** the agent sets
  z, builds an Hα+[N II] model with Smart Constraints, fits one spaxel and reports it.
  The result matches the same steps done by hand.
- **Stage 3 — the Support tab (launcher + terminal).** **Checkpoint:** a "Claude Code" click
  starts the user's CLI already connected to this HyperCube; a missing CLI gives the
  install prompt; "Plain terminal" works as a shell.
- **Stage 4 — watching.** **Checkpoint:** a recorded session where every agent step is
  visible in the GUI as it happens, and pause / confirm / undo behave as specified.
- **Stage 5 — acceptance.** A fresh agent with only `AGENT_GUIDE.md` (never `CLAUDE.md`)
  performs the outflow task on a real cube, scored against the hand analysis.

## Risks / notes

- **Security.** The server binds to loopback only, requires the token, and checks Origin.
  The terminal is a real shell (that is the point); the agent CLIs keep their own permission
  prompts.
- **Thread safety.** Every tool body runs on the Qt thread. Long tools (cube fit) must not
  hold the HTTP request open past client timeouts: Stage 2 returns a job id with
  `get_job` polling, or MCP progress notifications if the client supports them.
- **MCP protocol drift.** The hand-rolled server implements a small, stable subset;
  `test_agent_server.py` pins it.
- **Trademarks.** The launcher uses plain-text product names to say what is compatible;
  no logos.

## Stage 0 findings (2026-12-09)

| Item | Result |
|---|---|
| `mcp` SDK, `uvicorn`, `ptyprocess`, `PyQtWebEngine` in the hypercube env | **none installed.** The server is stdlib-only by design, so this does not block Stages 1–2. The terminal emulator choice (a) / (b) is still open for Stage 3. |
| Installed CLIs (via the login shell) | `claude` 2.1.340 and `codex` 0.156.1 in `~/.local/bin`; `gemini` absent. `~/.local/bin` is exactly the PATH a Finder-launched app misses. |
| Claude Code per-launch MCP | `--mcp-config <file>` (+ `--strict-mcp-config` to exclude the user's other servers); `type: http` with an `Authorization` header. |
| Codex per-launch MCP | `-c mcp_servers.<name>.url="…"` + `bearer_token_env_var="HYPERCUBE_MCP_TOKEN"`: the token stays out of argv. Confirmed from `codex mcp add --help`; **a live Codex session has not been run yet.** |

## Stage 1 outcome (2026-12-09)

**Built:**
- `HyperCube_Agent.py`: protocol, HTTP transport, connection file, CLI commands, `find_cli`.
- `HyperCube_AgentTools.py`: the 8 read-only tools plus the `hypercube://guide` and
  `hypercube://state` resources.
- `AGENT_GUIDE.md`.
- `hypercube_mcp_bridge.py`.
- In `HyperCube.py`:
  - `_GuiInvoker` (queued signal + Event; runs inline when already on the GUI thread);
  - `ViewerWindow.start_agent_server` / `stop_agent_server` (also stopped in `closeEvent`);
  - **Support → Agent Server…** (start/stop, status, connected clients, copyable `claude` /
    `codex` / stdio-bridge commands).

**Tests:** `test_agent_server.py` (17, offline) covers:
- the protocol: initialize, tool listing and calls, argument validation, failures as
  `isError`, resources, activity events;
- HTTP: 401 on a wrong token, 403 on a foreign Origin, 202 for notifications, 405 for GET;
- the bridge, including a clear error when no server is running;
- the 0600 connection file, with the Codex token kept out of argv;
- every tool on a synthetic Hα cube;
- tool bodies running on the GUI thread when called over HTTP from a worker thread.

**Full suite:** 440 passed, 2 skipped.

**Checkpoint, live:** HyperCube offscreen with the Spitzer SL1 cube (NGC 3938 H II region,
z = 0.002696). `claude -p … --mcp-config --strict-mcp-config --allowedTools mcp__hypercube`
connected, and in 6 turns ($0.18) called get_state → read hypercube://guide → get_map
white_light → get_spectrum (8, 2). It described the cube correctly (Spitzer IRS SL1,
117×9×31, 7.53–14.74 µm, MJy/sr, R≈95, nothing fitted). It identified the brightest line as
**[Ne II] 12.81 µm** (peak 12.812 µm, library match 12.8135), and on its own noted the
12.7 µm PAH blend and that the 11.3 µm feature is PAH, not a line (the [Ni I] 11.31
mislabel found by hand on 2026-12-08).

**Notes for Stage 2:**
- `get_spectrum` draws data, ±1σ and library lines, but **not the fitted model**: rebuilding
  M(θ) from a fit row belongs with the Stage-2 fit tools (one evaluator shared with the
  kernel; see the CiK note that slope·λ + intercept uses absolute λ). Until then,
  `get_screenshot panel=spectrum` shows the GUI's own model overlay.
- Long tools need a job id plus `get_job` (the HTTP request must not outlive client
  timeouts).
- The tools are **declared read-only** to the client (`readOnlyHint`), so CLIs that ask
  permission for write tools will still ask for Stage-2 tools. Keep that honest.

## Stage 2 outcome (2026-12-09)

**Built (in `HyperCube_AgentTools.register_actions`):**
- `select_spaxel`: a click + L, so the user's mouse cannot redirect the agent.
- `set_source`: name, z, NED by name. It runs OFF the GUI thread (`Tool.on_gui=False`), and
  the user's name is kept.
- `add_continuum_region`: linear continuum seeded with `hct.seed_linear_continuum`; refuses
  overlaps and ranges with fewer than 5 channels.
- `add_line`: by rest λ at the current z; 1–3 components; amplitude measured above the
  continuum; σ about 1.3× instrumental; the GUI's default bounds unless `vel_window_kms`.
- `remove_line` / `remove_region`: through the GUI's delete handlers.
- `smart_constraints`: `hcsc.build_plan` with the dialog's per-scenario defaults, then
  `_apply_smart_constraint_plan`.
- `fit_spaxel`: `_fit_single_spaxel_impl`, the Fit button's own path. Returns rows in user
  units, parameters at a bound, and a screenshot of the spectrum panel.
- `fit_cube`: asks the user, then runs as a QTimer job; `get_job` reports progress.
- `save_fit` / `save_session`: ask first, defaults beside the cube.
- `get_job`, `get_journal`, and the `hypercube://journal` resource.

`save_session` was split into the dialog plus `save_session_to(path)`.

**Rules:**
- **Rows use the template schema.** Hand-built GUI rows omit `constraints`/`kgroup`.
- **Structural additions reach the active model, `base_df*` and every
  `spaxel_overrides` entry**, the same consistency the GUI's delete handlers keep. Without
  this, a lock/unlock after a single fit silently drops the agent's line (tested).
- **New `region_ID` = max+1** (see the finding below).
- **State-changing tools refuse** while a job runs, or while the user is mid-edit of one
  spaxel.
- **The user's consent** comes through `_ask`, a GUI dialog. The agent cannot answer it,
  and a refusal returns to the agent as a tool error.

**Tests:** `test_agent_actions.py` (8, offline): build + fit on a synthetic Hα+[N II] cube
recovers v and σ within 5 km/s; **the agent path gives the identical numbers to the Fit
button on the same model**; additions survive lock/unlock; errors explained; consent and
the cube-fit job; the busy guard; saves ask first; NED off the GUI thread.

**Full suite:** 448 passed, 2 skipped.

**Bug caught by the tests:** σ came back in Å labelled km/s, because `to_export_units` needs
the centroid column and the tool had dropped it before converting. Fixed with
`_export_pick`: convert the full rows, then select columns.

**Checkpoint, live (Claude Code, UGC 05101 RH2, z unset):** 16 turns, no tool errors.
- It read the guide and resolved z = 0.039367 from NED (name kept).
- It chose (73, 59) from a continuum-subtracted Hα band map, then added the region
  6710–6945 Å and Hα + [N II] 6548/6583.
- It applied Smart Constraints (quiescent) and fit the spaxel.

The fit is identical to the Fit button's (code path; test above). The report was correct and
honest:
- Hα −13 km/s, σ 231 km/s, [N II]/Hα 1.69, **rchisq_w 64 = poor**;
- the cause, read from the picture: an unfit broad blue wing and peaked cores;
- the ±0.2 km/s errors flagged as meaningless under model misfit;
- a telluric band inside the region, and no stellar-absorption correction;
- the model-fixed 6583/6548 ratio flagged as an assumption;
- it proposed the outflow scenario rather than doing it unasked.

The GUI showed every step (screenshot: locked spaxel, z in the status bar, fit and
residuals, the region card with K1). The old hand fit `UGC05101_SingleLines_Fit.csv` is NOT
a usable reference: z = 0.039, the nucleus was never fitted, and rchisq_w ≈ 500 (older
code).

**Finding (GUI, not fixed):** D/S/P continuum placement assigns `region_ID = len(df_cont)`
(three sites in `keyPressEvent`, `_spline_finalize` and `_poly_finalize`, plus
`_ensure_fit_params_open_and_add_region`). After a delete this duplicates an ID: with
regions 0 and 1, delete 0 and add one, and there are two regions with ID 1.

**Deferred to Stage 2b:** Rectify, Mask Spaxels, Self-Sky, the S/N gate, stellar continua,
editing individual bounds and constraints, and Undo (Stage 4 journal).

## Stage 3 outcome (2026-12-09)

**Dependency:** `PyQtWebEngine 5.15.7` (+ `PyQtWebEngine-Qt5 5.15.19`, matching the env's
PyQt5-Qt5 5.15.19) installed with pip into the hypercube env. HyperCube imports it at
startup (~0.05 s) with `AA_ShareOpenGLContexts`, because QtWebEngine cannot be imported
after the QApplication exists. Without it, HyperCube runs and the Support tab says how to
install it.

**xterm.js vendored** in `hypercube_term/`: `@xterm/xterm` 5.5.0 + `@xterm/addon-fit` 0.10.0,
npm sha512 integrity verified, MIT (`LICENSE.xterm`). **xterm 6 does NOT work**: class static
blocks are a syntax error in QtWebEngine 5.15's Chromium 87 (checked), so the page loads
blank. `hypercube_term/README.md` pins this.

**Built:**
- `HyperCube_Pty.py` (Qt-free): `pty.fork` + exec, a reader thread, `TIOCSWINSZ` resize,
  SIGHUP→TERM→KILL of the process group. It **drops the parent terminal's identity**
  (`TERM_PROGRAM=Apple_Terminal`, `TERM_SESSION_ID`, …). Inherited, it made zsh run
  Terminal.app's session save/restore against a session that is not ours ("Restored
  session: …").
- `HyperCube_Terminal.py`:
  - `TerminalWidget` (xterm.js ⇄ QWebChannel `pty` object ⇄ pty). Bytes cross as base64 so
    split UTF-8 reassembles.
  - `SupportPanel` (QDialog → Workbench tab `support`): launcher page (Claude Code / Codex /
    Plain terminal) over the terminal page (Restart, Agents…).
- **Support → Support Astronomer…** in the menu. `closeEvent` ends the session.

**Launch rules (each learned in the live check):**
- **CLI detection is through the login shell, in a background task.**
- **An agent runs as `$SHELL -l -i -c '<printf the command>; <command>; exec $SHELL -l'`**,
  not typed into a starting shell. Typing raced zsh's silent conda start-up, so the command
  was echoed before the prompt and appeared twice. Now it shows once, gets the user's real
  PATH, and leaves an ordinary shell when the CLI exits.
- **Agent CLIs start in `~/.hypercube/agent/workspace`**, not the cube's folder. A CLI asks to
  "trust" its starting folder (read/edit/execute); the agent drives HyperCube through MCP
  and needs no access to the data folder. The plain terminal opens beside the cube.
- **The token never appears in argv or shell history.** Claude Code gets it from the 0600
  `--mcp-config` file; Codex and the plain shell get `HYPERCUBE_MCP_TOKEN` in the
  environment.
- **A missing CLI** shows its official install command. "Type the install command" puts it
  at a prompt WITHOUT Return; "Open install page" opens the docs.
- **Closing the tab ends the session** (ToolHost cannot veto a close; no confirmation).
  Starting a different agent over a live session asks first.

**Tests:**
- `test_pty.py` (5): I/O, tty + size, resize, terminate, missing program, no inherited
  terminal identity.
- `test_support_panel.py` (4, offscreen QtWebEngine): both directions through xterm.js,
  launch-found (runs, returns to a shell, closing the tab kills it), missing (typed not
  run), plain shell has the env.

**Full suite:** 457 passed, 2 skipped.

**Checkpoint, live (offscreen HyperCube, the user's real zsh + CLIs, no prompts sent, so no
plan usage):**
- **Claude Code:** found in 0.2 s, launched with `--mcp-config` in the workspace, and its
  full-screen UI rendered in the tab (screenshot: Support tab docked beside Fit
  Parameters).
- **Codex 0.156.1:** launched with the `-c mcp_servers.hypercube.*` overrides and showed its
  own update prompt. **Codex's MCP connection is still unverified live.** The first time
  through, check that `/mcp` in Codex lists `hypercube`.

**Not verified offscreen:** copy/paste shortcuts (Cmd-C/Cmd-V) and IME input in the real
window. Check on first use.

## Stage 4 outcome (2026-12-09)

`HyperCube_AgentWatch.py` (`AgentWatch`, `Banner`, `AgentLogPanel`). It is created by
`start_agent_server` and detached by `stop_agent_server` (which first releases a paused
call). The server gained `before_call` / `after_call` hooks and a per-call id. Every `end`
event carries its summary and journal index, so the log never has to guess which journal
entry a row is.

**Built, against the spec's list:**
- **Banner:** a full-width strip above the status bar, shown while the server is on. It
  reads "🤖 Claude Code · fitting (73, 59)…" in plain English (`hctools.describe`) and has
  Pause/Resume, Instant/Watchable and Log. **The status bar was too full** — in the first
  screenshot the banner was cut to "🤖 Cl".
- **Where it is looking:** a cyan dashed box on the spaxel whose spectrum or fit rows the
  agent reads, placed through `_place_spaxel_box` so it is right in a rotated or flipped
  view. Its actual selection stays the ordinary red box (it locks the spaxel).
- **The relevant tab** — DEVIATION from "brought forward":
  - When the user is in the Support or Agent Log tab, the agent's edits flash the Fit
    Parameters tab label amber instead of pulling it in front. Pulling it forward would
    take the terminal away from the person typing to the agent.
  - In any other case Fit Parameters comes forward as before.
- **Agent Log tab** (Support → Agent Log, or the banner's Log):
  - Columns: time, plain step, tool, result (✓ / ✗ / "↶ undone", struck through), seconds.
  - **Undo last change.**
  - **Export journal…**: JSON of the successful, not-undone state changes.
  - **Replay journal…**: runs them through the same tools; consent steps still ask; it
    waits for a cube fit; it stops at the first error.
- **Undo:**
  - The undoable tools are `set_source`, `add_continuum_region`, `add_line`,
    `remove_line`, `remove_region`, `smart_constraints` and `fit_spaxel`. Each snapshots
    the model state first: `df_obs`, `df`, `df_cont`, the base frames, every
    `spaxel_overrides` entry, `df_fit`, and the current/locked spaxel.
  - Undo history is 30 deep and shared between the user's button and the agent's new
    `undo` tool.
  - **Every agent step is now all-or-nothing:** a step that raises part-way is rolled back
    to its snapshot.
  - Cube fits and saves are not undoable: a cube fit replaces `df_fit` for every spaxel,
    and snapshotting that per step is too large.
- **Watch speed:** Watchable holds 0.6 s after each *visible* step only; reads stay
  instant.
- **Pause:** the agent's next call waits (its current call finishes). After 30 min it
  returns a tool error that tells the agent to ask the user.
- **Take the wheel:** needed no new code. Tool bodies run on the Qt thread, so the user's
  clicks during an agent step queue behind it instead of racing it; Pause covers the gap
  between steps.
- **Confirmation gates:** unchanged from Stage 2 (HyperCube dialogs; a refusal is a tool
  error).

**Agent-facing:** `INSTRUCTIONS` and `AGENT_GUIDE.md` tell the agent about watching,
pause, the shared undo history ("re-check state rather than assume"), and the `undo` tool.

**Tests:** `test_agent_watch.py` (8):
- the banner and log follow the calls;
- the look marker lands on the right spaxel;
- undo restores df / base_df / overrides and marks the journal, and the user's Undo shares
  the history;
- a failed step is rolled back;
- pause holds a call and times out to a tool error;
- watchable holds visible steps only;
- the terminal stays in front and the Fit tab flashes;
- export → replay rebuilds an identical model.

**Full suite:** 465 passed, 2 skipped.

**Checkpoint (offscreen, UGC 05101 RH2, a scripted MCP client in another thread — the
same path a real agent takes, but no plan usage):** 11 steps — source, spaxel (73, 59),
Hα+[N II] model, Smart Constraints, fit, add a wing, undo it, look at (60, 50). The
screenshot shows:
- the banner mid-step;
- the cyan look box;
- the log with the undone wing struck through;
- the model back to three lines.

**Not yet seen:** a real Claude Code session under the banner, and Pause pressed during a
live agent's work. Check both on first use.

## Post-Stage-4 addition: sky layers for agents (2026-12-09)

Prompted by a real session: the user asked Claude Code for "a background Pan-STARRS image at
50% opacity" on the NGC 3938 SL1 cube, and it had no tool to do it. New tools
(`register_sky` in `HyperCube_AgentTools.py`), all through the GUI's own Sky Layers code:

- `list_sky_layers`: the layers, top first, with opacity, plus the presets.
- `add_sky_layer(survey, opacity_pct, position=top|below_cube, resolution)`:
  - `survey` is a preset name (matched loosely) or any HiPS ID;
  - the call blocks off the Qt thread until the fetch finishes (up to 3 min);
  - a failed fetch returns a tool error.
- `set_sky_layer(layer, opacity_pct, visible, move)`.
- `remove_sky_layer` (the cube itself is refused).

Not yet exposed: catalog layers, the archive browser, and the survey browser.

**Bug fixed in the server:** a handler returning ONE content block (`return json_text(...)`)
was serialized as a dict, so the agent got JSON inside JSON. `_coerce` now recognises a lone
block.

Tests: `test_agent_sky.py` (5; the fetch is stubbed). The live checkpoint on NGC 3938 put
Pan-STARRS on top of the cube at 50%.

## Post-Stage-4 addition: refining tools (2026-12-09)

Prompted by the same NGC 3938 session. The agent reported it could not fix σ (faint
spaxels ran from 400 to more than 4000 km/s), set the S/N gate, or run Rectify. New tools
(`register_refine`):

- **`set_line_parameter(line|"all", parameter, value, min, max, fix, at_instrument)`:**
  - σ and velocity are in km/s; velocity is measured from systemic at the current z.
  - fix = bounds of ±1 ppm around the value. The kernel has no `vary` column, so this is
    how a fixed parameter reaches lmfit unchanged.
  - Applied to `df`, `base_df` and every override.
  - Undoable.
- **`set_snr_gate(threshold, lines)`:**
  - Builds the per-line S/N maps through the Mask Spaxels code (`_snr_per_line_maps`) and
    combines them as "any line ≥ threshold", which is the template-portable form.
  - `threshold ≤ 0` restores the load-time pass-all map (1e8). Leaving the old map in
    place with a 0 cut would still drop NaN-S/N spaxels; the GUI's own Unmask has that
    gap.
  - Undoable (`snr_map` and `snr_value` are now in the undo snapshot).
- **`rectify(criteria, mode, include_failed, neighbours, radius, max_passes, never_worse)`:**
  - Selects spaxels exactly as the dialog does (`_rectify_flagged`, failed fits, then the
    fit gate) and calls `fit_cube(refit=True, …)`.
  - Quality criteria named by the agent become the donor gate; the default is
    core/continuum ≤ 2.
  - Asks the user first and runs as a `get_job` job.

**Live run** (NGC 3938 SL1, scripted client): the [Ne II] 12.81 model with σ pinned at
1340 km/s (from R = 95), a ±1500 km/s velocity window, and an S/N ≥ 3 gate.
- 32 of 279 spaxels passed the gate and were fitted: median rchisq_w 1.33; 19% have
  rchisq_w > 3.
- Every fitted σ is 1340 km/s.
- Rectify re-fit the 6 core/continuum > 2 spaxels without changing the summary
  (never-worse kept the incumbents).

**Caveat:** R = 95 is SL1's nominal R at 11.1 µm. IRS R rises roughly linearly with λ
across the order, so the instrumental σ at 12.8 µm is probably ~10–15% too broad. The
guide tells the agent to say so.

**Pre-existing, noticed here, not changed:** `snr_map` at load is `np.zeros((nx, ny)) +
1E8`. That is transposed relative to the (ny, nx) the gate code assumes (harmless only while
it is constant), and it is the source of the status bar's "SNR 100000000.0".

Tests: `test_agent_refine.py` (4).

## Post-Stage-4 addition: the rest of the GUI's model/data tools (2026-12-09)

`register_more` in `HyperCube_AgentTools.py`. Each tool goes through the GUI's own code
path; none adds a parallel implementation.

- **`set_constraints(line, constraints|add|clear)`:**
  - Same syntax and the same 5-slot list as the constraint editor; propagated to
    `df`, `base_df` and the overrides.
  - **Validated by building the fit parameters exactly as a fit does**
    (`HyperCube_fit.build_params` + `add_dataframe_constraints_to_params`, stdout
    captured, every expression evaluated). A constraint that does not build is refused and
    rolled back. The applier only *prints* warnings, so a bad constraint is otherwise
    silently ignored.
- **`set_kinematic_group(lines, K1–K5|"")`:** writes the `kgroup` columns, calls the GUI's
  `_sync_kgroup_constraints`, propagates the result, and validates it the same way.
- **`mask_spaxels(criteria|clear)`:**
  - Criteria are ANDed over any fit map, white light, or a channel map with sidebands
    (`hcss.channel_map`, identical to the C-key map). Spaxels outside a map's domain are
    kept, as in the GUI.
  - Feeds `fit_gate`. `_spaxel_mask` is in the undo snapshot.
  - S/N cuts stay in `set_snr_gate`, which writes the template-portable form.
- **`self_sky(vetoes, statistic, mode, blocks, artifact, preview, revert)`:**
  - Veto builders are the dialog's (faintest %, threshold, channel map, fit map via
    `_selfsky_veto_from_map`), always on the pristine cube.
  - A pool below the floor blocks, and the hatched pool is shown.
  - `artifact` arms `check_veto_window`, so a circular veto is refused.
  - Applying asks the user and uses `apply_selfsky` + `propagate_sky_variance`.
  - Refused if the FITS file already carries a self-sky subtraction.
  - **Write to FITS stays GUI-only.**
- **`add_stellar_continuum(library, range, moments, degree, mdegree, σ guess, mask_lines)`**
  → `_fit_stellar_for_spaxel`. Å cubes only; an unknown library lists the available ones.
  **`fit_stellar_cube`** → `_fit_stellar_cube_impl` as a consented `get_job` job.
- **`add_catalog_layer(catalog, wide)`** (preset or VizieR table ID) →
  `_sky_add_async(hccat.catalog_layer)`, waiting off the Qt thread.
  - Returns the sources with RA/Dec (6 decimal places, not significant figures — 6 sig
    figs is ~4″), cube x/y and `in_cube`.
  - **`get_catalog_sources(layer)`** reads them again.

### HOST BUG FOUND AND FIXED: velocity ties to forbidden lines were silently dropped

The GUI's own K-group sync was refused by `set_kinematic_group`'s validation. Cause:
- `_apply_velocity_constraint` took the text after the reference name with
  `right_side.split(']', 1)`, i.e. at the FIRST `]`.
- For `vel == vel_[[N II]_6548]` that leaves `_6548]` as the "offset", which does not parse.
- The tie was dropped with only a console warning.

Since velocity constraints were added (ce424a1, 2026-06-22), **every velocity tie, window
or one-sided bound whose reference line has a bracketed name ([N II], [S II], [O III], …)
was ignored**. That covers K-groups (the reference is the group's first or flagged line),
Smart Constraints' `vel == vel_[core] …` windows on forbidden-line cores, and hand-written
ties. The σ and flux ties were unaffected. It is fixed by splitting at the last `]`; the
GUI, batch and pool workers share the function.

Verified on Hα + [N II] in K1:
- before: `cen2`/`cen3` had no expression;
- after: `1.00225 * cen1 + offset` and so on;
- a regression test covers a ±300 km/s window on a bracketed name.

**Fits made with such ties should be re-run.** For the affected lines, their velocities
were fitted independently.

Tests: `test_agent_more.py` (8). Full suite 482 passed, 2 skipped.

**Live check (NGC 3938 SL1):**
- SIMBAD (wide) returned 4 sources in 0.6 s, and Gaia DR3 returned 2 in the field.
- SN 1964L falls at cube pixel (29, 0.6), on the bright clump at (29, 1).
