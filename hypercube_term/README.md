Vendored terminal front end for the Support tab (HyperCube_Agent_SPEC.md, Stage 3).

| file | package | version | npm integrity |
|---|---|---|---|
| xterm.js, xterm.css, LICENSE.xterm | @xterm/xterm | 5.5.0 | sha512-hqJHYaQb5OptNunnyAnkHyM… (verified 2026-12-09) |
| addon-fit.js | @xterm/addon-fit | 0.10.0 | sha512-UFYkDm4HUahf2lnEyHvio51… (verified 2026-12-09) |

MIT licensed (LICENSE.xterm). **Do not upgrade to xterm 6**: it uses JavaScript
(class static blocks) that QtWebEngine 5.15's Chromium 87 cannot parse — the
page loads blank. 5.5.0 was checked to run there.

terminal.html is HyperCube's own glue (QWebChannel ⇄ the pty in HyperCube_Terminal.py).
