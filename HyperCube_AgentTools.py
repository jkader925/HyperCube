"""The Support Astronomer's tools (HyperCube_Agent_SPEC.md). Stage 1: read-only.

`register(server, viewer)` adds every tool to an `HyperCube_Agent.McpServer`.
Tool bodies run on the Qt thread (the server marshals them), so they may read
the viewer and the GUI's module globals freely.

The GUI's globals (FITS_DATA, df_fit, wavelengths, …) are read through
`sys.modules[type(viewer).__module__]`: HyperCube normally runs as __main__,
and `import HyperCube` here would load a second, empty copy of it.

Coordinates: every x, y is a 0-based pixel of the ORIGINAL cube (numpy
data[:, y, x]), whatever rotation/flip the user has applied to the view.
"""
from __future__ import annotations

import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import HyperCube_Agent as hca
from HyperCube_Agent import ToolError, Tool, Resource, text, json_text, image_png

GUIDE_PATH = Path(__file__).with_name('AGENT_GUIDE.md')

INSTRUCTIONS = """\
You are connected to a running HyperCube session: an interactive tool for fitting emission \
lines in every spaxel of an IFU data cube. The user is watching the same window.
Before acting, read the resource hypercube://guide (conventions, workflows, pitfalls) and \
call get_state to see what is loaded.
Coordinates are 0-based pixels of the original cube (x = column, y = row). Line widths are \
velocity dispersions in km/s; wavelengths are in the cube's own unit (get_state.wave_unit).
Prefer looking at evidence (get_spectrum, get_map with images) over assuming. Say when a \
result is uncertain. You can build the model (set_source, add_continuum_region, add_line, \
smart_constraints), fit one spaxel (fit_spaxel) and, with the user's consent, the cube \
(fit_cube → get_job), and add/adjust sky imaging around the cube (add_sky_layer, \
set_sky_layer), with constraints, masks, self-sky, stellar continua and catalogs described in the \
guide. Every change appears live in the user's window; explain each step in \
a sentence. The user is asked before slow or file-writing steps; a refusal is final. The \
user can pause you and undo your changes (so re-check state rather than assume it); you \
can undo your own last change with undo."""


# ── helpers ─────────────────────────────────────────────────────────────────
def _G(viewer):
    return sys.modules[type(viewer).__module__]


def _cube(viewer):
    g = _G(viewer)
    d = getattr(g, 'FITS_DATA', None)
    if d is None or getattr(d, 'ndim', 0) != 3:
        raise ToolError('No data cube is loaded. Ask the user to open one (File → Open).')
    return g, d


def _wave(g, d):
    w = getattr(g, 'wavelengths', None)
    if w is None or len(w) != d.shape[0]:
        return np.arange(d.shape[0], dtype=float)
    return np.asarray(w, dtype=float)


def _z(g):
    try:
        z = float(g.df_obs.loc[0, 'redshift']) if len(g.df_obs) else np.nan
        return z if np.isfinite(z) else None
    except (TypeError, ValueError, KeyError):
        return None


def _f(v, nd=4):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(v) else float(f'{v:.{nd}g}')


def _xy(d, x, y):
    nx, ny = d.shape[2], d.shape[1]
    if not (0 <= x < nx and 0 <= y < ny):
        raise ToolError(f'spaxel ({x}, {y}) is outside the cube (x 0–{nx - 1}, y 0–{ny - 1})')
    return int(x), int(y)


def _png(fig, dpi=110):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    return buf.getvalue()


def _fig(w=7.5, h=3.6):
    from matplotlib.figure import Figure
    return Figure(figsize=(w, h))


def _fit_frame(g):
    df = getattr(g, 'df_fit', None)
    if not isinstance(df, pd.DataFrame) or df.empty:
        return None
    return df


def _export(g, frame):
    """User-facing units (σ in km/s, unit suffixes): the same conversion the CSV uses."""
    try:
        return g.to_export_units(frame)
    except Exception:
        return frame


def _fit_rows(g, x, y):
    df = _fit_frame(g)
    if df is None or 'spaxel_x' not in df.columns:
        return None
    m = (pd.to_numeric(df['spaxel_x'], errors='coerce') == x) & \
        (pd.to_numeric(df['spaxel_y'], errors='coerce') == y)
    return df[m]


_ROW_COLS = ('LineName', 'region_ID', 'amp_fit', 'amp_std', 'cen_fit', 'vel_fit', 'vel_std',
             'sigma_fit', 'sigma_std', 'rchisq_w', 'noise_source', 'success')


def _export_pick(g, rows, wanted=_ROW_COLS):
    """User units FIRST (σ→km/s needs the centroid column), then the wanted
    columns under their unit-suffixed names."""
    ex = _export(g, rows)
    cols = [c for b in wanted for c in ex.columns if c == b or c.startswith(b + '_')
            and not any(c.startswith(o + '_') or c == o for o in wanted if o != b and o.startswith(b))]
    return ex[list(dict.fromkeys(cols))]


def _row_summary(g, rows):
    if rows is None or rows.empty:
        return None
    return _export_pick(g, rows).to_dict(orient='records')


def _maps(viewer):
    try:
        return viewer._rectify_available_maps() or []
    except Exception:
        return []


def _white_light(d):
    with np.errstate(all='ignore'):
        return np.nanmedian(np.where(np.isfinite(d), d, np.nan), axis=0)


def _band(d, w, lo, hi, clo=None, chi=None):
    sel = (w >= min(lo, hi)) & (w <= max(lo, hi))
    if not sel.any():
        raise ToolError(f'no channels between {lo} and {hi}')
    dw = np.abs(np.gradient(w))[sel][:, None, None]
    with np.errstate(all='ignore'):
        m = np.nansum(d[sel] * dw, axis=0)
        if clo is not None and chi is not None:
            cs = (w >= min(clo, chi)) & (w <= max(clo, chi)) & ~sel
            if not cs.any():
                raise ToolError('continuum window has no channels outside the band')
            m = m - np.nanmedian(d[cs], axis=0) * float(dw.sum())
    return m


def _render_map(arr, title, unit='', mark=None):
    fig = _fig(5.6, 5.0)
    ax = fig.add_subplot(111)
    finite = arr[np.isfinite(arr)]
    vmin, vmax = (np.percentile(finite, [1, 99.5]) if finite.size else (0, 1))
    im = ax.imshow(arr, origin='lower', cmap='magma' if 'vel' not in title.lower() else 'RdBu_r',
                   vmin=vmin, vmax=vmax, interpolation='nearest')
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if unit:
        cb.set_label(unit)
    if mark is not None:
        ax.plot([mark[0]], [mark[1]], marker='+', color='cyan', ms=14, mew=2)
    ax.set_xlabel('x (pix)')
    ax.set_ylabel('y (pix)')
    ax.set_title(title, fontsize=10)
    return _png(fig)


def _stats(arr):
    a = np.asarray(arr, float)
    f = a[np.isfinite(a)]
    if not f.size:
        return {'n_finite': 0}
    iy, ix = np.unravel_index(np.nanargmax(np.where(np.isfinite(a), a, -np.inf)), a.shape)
    return {'n_finite': int(f.size), 'min': _f(f.min()), 'p16': _f(np.percentile(f, 16)),
            'median': _f(np.median(f)), 'p84': _f(np.percentile(f, 84)), 'max': _f(f.max()),
            'max_at_xy': [int(ix), int(iy)]}


# ── tools ───────────────────────────────────────────────────────────────────
def register(server: hca.McpServer, viewer):
    T = server.add_tool

    # get_state -------------------------------------------------------------
    def get_state():
        g = _G(viewer)
        d = getattr(g, 'FITS_DATA', None)
        st = {'hypercube': 'running'}
        if d is None:
            st['cube'] = None
            st['hint'] = 'Nothing is loaded yet.'
            return st
        w = _wave(g, d) if getattr(d, 'ndim', 0) == 3 else None
        hdr = getattr(g, 'FITS_HEADER', None)
        st['cube'] = {
            'path': str(getattr(viewer, 'fits_path', '') or ''),
            'kind': 'cube' if d.ndim == 3 else f'{d.ndim}-D',
            'shape_lambda_y_x': list(d.shape),
            'wave_unit': g.wave_label() if hasattr(g, 'wave_label') else getattr(g, 'WAVE_UNIT', '?'),
            'wave_range': [_f(w[0], 7), _f(w[-1], 7)] if w is not None else None,
            'channel_width': _f(np.nanmedian(np.abs(np.diff(w))), 4) if w is not None and len(w) > 1 else None,
            'flux_unit': (hdr.get('BUNIT') if hdr is not None else None),
            'flux_scale_factor': str(getattr(viewer, 'fluxscalefactor', 1)),
            'object_keyword': (hdr.get('OBJECT') if hdr is not None else None),
        }
        obs = g.df_obs
        st['source'] = {'name': str(obs.loc[0, 'sourcename']) if len(obs) else '',
                        'redshift': _z(g),
                        'resolving_power': _f(obs.loc[0, 'resolvingpower']) if len(obs) else None,
                        'R_provenance': getattr(g, 'R_PROVENANCE', '')}
        st['noise'] = {k: str(v) for k, v in (getattr(g, 'ERROR_INFO', {}) or {}).items()}
        st['current_spaxel_xy'] = list(viewer.current_spaxel) if getattr(viewer, 'current_spaxel', None) else None
        st['spaxel_locked'] = bool(getattr(viewer, 'locked', False))
        cont, lines = g.df_cont, g.df
        st['model'] = {
            'continuum_regions': [
                {'region': int(r['region_ID']) + 1 if pd.notna(r.get('region_ID')) else None,
                 'x1': _f(r['x1'], 7), 'x2': _f(r['x2'], 7), 'type': r.get('cont_type') or 'linear'}
                for _, r in cont.iterrows()] if len(cont) else [],
            'lines': [
                {'name': r['Line_Name'], 'rest': _f(r['Rest Wavelength'], 7),
                 'region': int(r['region_ID']) + 1 if pd.notna(r.get('region_ID')) else None,
                 'kgroup': r.get('kgroup') if pd.notna(r.get('kgroup')) and r.get('kgroup') not in ('', False) else None}
                for _, r in lines.iterrows()] if len(lines) else []}
        fit = _fit_frame(g)
        if fit is None:
            st['fit'] = None
        else:
            sp = fit[['spaxel_x', 'spaxel_y']].drop_duplicates() if 'spaxel_x' in fit.columns else []
            st['fit'] = {'rows': int(len(fit)), 'spaxels': int(len(sp)),
                         'lines': sorted(map(str, fit['LineName'].dropna().unique()))
                         if 'LineName' in fit.columns else []}
        st['self_sky'] = ('in FITS file' if getattr(g, 'SELFSKY_IN_FILE', None)
                          else 'applied' if getattr(g, 'SELFSKY_RESULT', None) is not None else 'off')
        mask = getattr(viewer, '_spaxel_mask', None)
        st['masked_spaxels'] = int(np.count_nonzero(mask)) if mask is not None else 0
        sky = getattr(viewer, 'sky', None)
        try:
            st['sky_layers'] = [{'name': l.name, 'kind': l.kind, 'visible': bool(l.visible)}
                                for l in sky.layers] if sky is not None else []
        except Exception:
            st['sky_layers'] = []
        try:
            st['open_tools'] = list(viewer.tool_host.keys())
        except Exception:
            pass
        return st
    T(Tool('get_state', 'What HyperCube has loaded right now: cube (shape, wavelength unit and '
           'range, flux unit), source name and redshift, noise model, current spaxel, the '
           'model (continuum regions and lines), fit status, self-sky, masks, sky layers. '
           'Call this first.', get_state, title='Get state'))

    # get_header --------------------------------------------------------------
    def get_header(keys=None, pattern=None, extension=None):
        g = _G(viewer)
        if extension in (None, '', 'loaded'):
            hdr = getattr(g, 'FITS_HEADER', None)
            if hdr is None:
                raise ToolError('No file is loaded.')
        else:
            from astropy.io import fits
            path = getattr(viewer, 'fits_path', None)
            if not path:
                raise ToolError('No file path is known for the loaded data.')
            with fits.open(path, memmap=True) as hdul:
                try:
                    ext = int(extension) if str(extension).lstrip('-').isdigit() else extension
                    hdr = hdul[ext].header.copy()
                except (KeyError, IndexError):
                    names = [f'{i}:{h.name}' for i, h in enumerate(hdul)]
                    raise ToolError(f'no extension {extension!r}; the file has {names}')
        cards = list(hdr.cards)
        if keys:
            want = {k.upper() for k in keys}
            cards = [c for c in cards if c.keyword.upper() in want]
        if pattern:
            rx = re.compile(pattern, re.I)
            cards = [c for c in cards if rx.search(c.keyword) or rx.search(str(c.value))]
        lines = [str(c) for c in cards[:400]]
        more = f'\n… {len(cards) - 400} more cards (narrow with keys/pattern)' if len(cards) > 400 else ''
        return '\n'.join(lines) + more if lines else 'no matching cards'
    T(Tool('get_header', 'FITS header cards of the loaded cube (default) or another extension '
           'of the same file. Filter with `keys` (exact names) or `pattern` (regex on name or '
           'value).', get_header,
           {'type': 'object', 'properties': {
               'keys': {'type': 'array', 'items': {'type': 'string'}},
               'pattern': {'type': 'string'},
               'extension': {'type': 'string', 'description': 'name or index; omit for the loaded one'}}},
           title='Get FITS header'))

    # get_spectrum --------------------------------------------------------------
    def get_spectrum(x=None, y=None, wave_min=None, wave_max=None, radius=0, plot=True,
                     values=False, max_points=1500):
        g, d = _cube(viewer)
        if x is None or y is None:
            cs = getattr(viewer, 'current_spaxel', None)
            if not cs:
                raise ToolError('give x and y (no spaxel is selected)')
            x, y = cs
        x, y = _xy(d, x, y)
        w = _wave(g, d)
        r = max(0, int(radius))
        y0, y1, x0, x1 = max(0, y - r), min(d.shape[1], y + r + 1), max(0, x - r), min(d.shape[2], x + r + 1)
        with np.errstate(all='ignore'):
            f = np.nanmean(np.asarray(d[:, y0:y1, x0:x1], float), axis=(1, 2)) if r else np.asarray(d[:, y, x], float)
        err = None
        ec = getattr(g, 'ERROR_CUBE', None)
        if ec is not None and getattr(ec, 'shape', None) == d.shape:
            with np.errstate(all='ignore'):
                e = np.asarray(ec[:, y0:y1, x0:x1], float)
                err = np.sqrt(np.nansum(e ** 2, axis=(1, 2))) / max(1, np.isfinite(e).sum(axis=(1, 2)).max()) \
                    if r else np.asarray(ec[:, y, x], float)
        sel = np.ones_like(w, bool)
        if wave_min is not None:
            sel &= w >= wave_min
        if wave_max is not None:
            sel &= w <= wave_max
        if not sel.any():
            raise ToolError(f'no channels in that window (cube covers {w[0]:.6g}–{w[-1]:.6g})')
        ws, fs = w[sel], f[sel]
        fin = np.isfinite(fs)
        if not fin.any():
            raise ToolError(f'spaxel ({x}, {y}) has no finite data in that window')
        cont = float(np.nanmedian(fs))
        ipk = int(np.nanargmax(np.where(fin, fs, -np.inf)))
        z = _z(g)
        ion, rest = g._identify_line(ws[ipk], z) if z is not None else ('', np.nan)
        summ = {'spaxel_xy': [x, y], 'box': f'{2 * r + 1}x{2 * r + 1} mean' if r else 'single spaxel',
                'window': [_f(ws[0], 7), _f(ws[-1], 7)], 'wave_unit': g.wave_label(),
                'n_channels': int(sel.sum()), 'median_flux': _f(cont),
                'peak': {'wave': _f(ws[ipk], 7), 'flux': _f(fs[ipk]),
                         'above_median': _f(fs[ipk] - cont),
                         'nearest_library_line': (f'{ion} (rest {rest:.6g})' if ion else None)},
                'flux_unit': (getattr(g, 'FITS_HEADER', {}) or {}).get('BUNIT')}
        if err is not None:
            es = err[sel]
            summ['noise_median'] = _f(np.nanmedian(es))
            if np.isfinite(es[ipk]) and es[ipk] > 0:
                summ['peak']['snr_per_channel'] = _f((fs[ipk] - cont) / es[ipk], 3)
        rows = _row_summary(g, _fit_rows(g, x, y))
        summ['fit_rows'] = rows if rows else 'not fitted'
        out = [json_text(summ)]
        if plot:
            fig = _fig()
            ax = fig.add_subplot(111)
            ax.step(ws, fs, where='mid', lw=0.8, color='k', label='data')
            if err is not None:
                ax.fill_between(ws, fs - err[sel], fs + err[sel], step='mid', color='0.6', alpha=0.4,
                                lw=0, label='±1σ')
            if z is not None:
                lib = g._line_library_in_wave_unit()
                obsw = lib['wavelength_AA'].astype(float).values * (1 + z)
                inwin = (obsw >= ws[0]) & (obsw <= ws[-1])
                if 0 < inwin.sum() <= 40:
                    for lw_, ion_ in zip(obsw[inwin], lib['ion'].values[inwin]):
                        ax.axvline(lw_, color='tab:blue', lw=0.5, alpha=0.5)
                        ax.text(lw_, 0.98, f' {ion_}', rotation=90, va='top', fontsize=6,
                                color='tab:blue', transform=ax.get_xaxis_transform())
            ax.set_xlabel(f'Observed wavelength ({g.wave_label()})')
            ax.set_ylabel(summ['flux_unit'] or 'flux')
            ax.set_title(f'spaxel ({x}, {y})' + (f', {2 * r + 1}×{2 * r + 1} box' if r else '')
                         + (f', z = {z:g}' if z is not None else ''), fontsize=10)
            ax.legend(fontsize=7, loc='upper left')
            out.append(image_png(_png(fig)))
        if values:
            step = max(1, int(np.ceil(len(ws) / max(10, int(max_points)))))
            out.append(json_text({'decimation': step, 'wave': np.round(ws[::step], 8).tolist(),
                                  'flux': [_f(v, 6) for v in fs[::step]],
                                  'sigma': [_f(v, 4) for v in err[sel][::step]] if err is not None else None}))
        return out
    T(Tool('get_spectrum', 'The spectrum of one spaxel (default: the one under the user\'s '
           'cursor) or the mean over a (2r+1)² box, optionally in a wavelength window. Returns '
           'a summary (peak, nearest library line at the current z, noise, the fit rows for '
           'that spaxel with σ in km/s), a plot with library lines marked, and optionally the '
           'values (decimated to ≤ max_points).', get_spectrum,
           {'type': 'object', 'properties': {
               'x': {'type': 'integer'}, 'y': {'type': 'integer'},
               'wave_min': {'type': 'number'}, 'wave_max': {'type': 'number'},
               'radius': {'type': 'integer', 'description': 'box half-size in spaxels (0 = one spaxel)'},
               'plot': {'type': 'boolean'}, 'values': {'type': 'boolean'},
               'max_points': {'type': 'integer'}}},
           title='Get spectrum'))

    # list_maps / get_map ---------------------------------------------------------
    def list_maps():
        _cube(viewer)
        out = ['white_light — median over wavelength (no fit needed)',
               'band — flux integrated over wave_min..wave_max, optionally minus the median of '
               'cont_min..cont_max (no fit needed)']
        out += [m['label'] for m in _maps(viewer)]
        return '\n'.join(out)
    T(Tool('list_maps', 'Names of the maps get_map can show: white light, a wavelength band, '
           'and every fitted-parameter and fit-quality map that exists.', list_maps,
           title='List maps'))

    def get_map(name='white_light', wave_min=None, wave_max=None, cont_min=None, cont_max=None,
                image=True):
        g, d = _cube(viewer)
        unit = ''
        if name == 'white_light':
            arr, title = _white_light(d), 'white light (median over λ)'
            unit = (g.FITS_HEADER or {}).get('BUNIT', '')
        elif name == 'band':
            if wave_min is None or wave_max is None:
                raise ToolError('band needs wave_min and wave_max')
            arr = _band(d, _wave(g, d), wave_min, wave_max, cont_min, cont_max)
            title = f'band {wave_min:g}–{wave_max:g} {g.wave_label()}' + \
                    (f' − cont {cont_min:g}–{cont_max:g}' if cont_min is not None else '')
            unit = f'{(g.FITS_HEADER or {}).get("BUNIT", "flux")} × {g.wave_label()}'
        else:
            maps = _maps(viewer)
            hit = [m for m in maps if m['label'] == name] or \
                  [m for m in maps if name.lower() in m['label'].lower()]
            if not hit:
                raise ToolError(f'no map {name!r}. Call list_maps.')
            if len(hit) > 1:
                raise ToolError(f'{name!r} matches {len(hit)} maps: ' + '; '.join(m['label'] for m in hit[:12]))
            m = hit[0]
            arr = np.full(d.shape[1:], np.nan)
            for (x, y), v in m['values'].items():
                if 0 <= y < arr.shape[0] and 0 <= x < arr.shape[1]:
                    arr[y, x] = v
            title = m['label']
        st = _stats(arr)
        st['map'] = title
        cs = getattr(viewer, 'current_spaxel', None)
        out = [json_text(st)]
        if image:
            out.append(image_png(_render_map(arr, title, unit, mark=cs)))
        return out
    T(Tool('get_map', 'Render a map (see list_maps) as an image (origin lower-left, x right, '
           'cyan + = the user\'s current spaxel) with statistics and the location of the '
           'maximum.', get_map,
           {'type': 'object', 'properties': {
               'name': {'type': 'string', 'description': "'white_light', 'band', or a list_maps label"},
               'wave_min': {'type': 'number'}, 'wave_max': {'type': 'number'},
               'cont_min': {'type': 'number'}, 'cont_max': {'type': 'number'},
               'image': {'type': 'boolean'}}},
           title='Get map'))

    # list_lines ------------------------------------------------------------------
    def list_lines(wave_min=None, wave_max=None, ion=None, limit=150):
        g, d = _cube(viewer)
        z = _z(g)
        if z is None:
            raise ToolError('No redshift is set, so library lines cannot be placed. The user can '
                            'set it with the Source button (or the agent can read OBJECT/RA/Dec '
                            'from get_header and suggest one).')
        w = _wave(g, d)
        lib = g._line_library_in_wave_unit()
        rest = lib['wavelength_AA'].astype(float).values
        obs = rest * (1 + z)
        lo = w.min() if wave_min is None else wave_min
        hi = w.max() if wave_max is None else wave_max
        m = (obs >= lo) & (obs <= hi)
        if ion:
            m &= lib['ion'].astype(str).str.contains(ion, case=False, regex=False).values
        rows = [{'ion': str(i), 'rest': _f(r, 7), 'observed': _f(o, 7),
                 'IP_eV': _f(p, 3) if p is not None else None}
                for i, r, o, p in zip(lib['ion'].values[m], rest[m], obs[m],
                                      lib['IP'].values[m] if 'IP' in lib.columns else [None] * m.sum())]
        note = (f'{len(rows)} library lines between {lo:.6g} and {hi:.6g} {g.wave_label()} at z = {z:g} '
                '(air wavelengths ≤ 1.1 µm, vacuum beyond).')
        if len(rows) > limit:
            note += f' Showing the first {limit}; narrow the window or filter by ion.'
        return [text(note), json_text(rows[:limit])]
    T(Tool('list_lines', 'Emission lines from HyperCube\'s line library that fall in the cube '
           '(or a window) at the current redshift, with rest and observed wavelengths in the '
           'cube\'s unit.', list_lines,
           {'type': 'object', 'properties': {
               'wave_min': {'type': 'number'}, 'wave_max': {'type': 'number'},
               'ion': {'type': 'string', 'description': "substring, e.g. 'O III' or 'H2'"},
               'limit': {'type': 'integer'}}},
           title='List library lines'))

    # get_fit_table -----------------------------------------------------------------
    def get_fit_table(x=None, y=None, line=None, columns=None, max_rows=60):
        g = _G(viewer)
        df = _fit_frame(g)
        if df is None:
            return 'No fit results yet.'
        sub = df
        if line:
            sub = sub[sub['LineName'].astype(str).str.contains(line, case=False, regex=False)]
        if x is not None and y is not None:
            sub = sub[(pd.to_numeric(sub['spaxel_x'], errors='coerce') == x) &
                      (pd.to_numeric(sub['spaxel_y'], errors='coerce') == y)]
        ex = _export(g, sub)
        cols = list(ex.columns)
        if columns:
            missing = [c for c in columns if c not in cols]
            if missing:
                raise ToolError(f'unknown column(s) {missing}; columns are: {", ".join(cols)}')
            ex = ex[columns]
        else:
            ex = ex[[c for c in cols if not c.startswith('cont_region') and c != 'color']]
        if x is not None and y is not None:
            return [text(f'{len(ex)} row(s) for spaxel ({x}, {y}).'),
                    text(ex.to_csv(index=False))]
        num = ex.select_dtypes('number')
        desc = num.describe(percentiles=[0.16, 0.5, 0.84]).T[['count', '16%', '50%', '84%']]
        head = (f'{len(ex)} rows' + (f' for lines matching {line!r}' if line else '') +
                f'; {ex[["spaxel_x_pix", "spaxel_y_pix"]].drop_duplicates().shape[0] if "spaxel_x_pix" in ex else "?"} spaxels. '
                'Column summaries (16/50/84th percentiles) below; ask for x, y for one spaxel\'s rows.')
        return [text(head), text(desc.round(4).to_csv()),
                text('first rows:\n' + ex.head(int(max_rows)).to_csv(index=False))]
    T(Tool('get_fit_table', 'Fit results in user units (σ in km/s; columns carry unit suffixes): '
           'one spaxel\'s rows (x, y), or a summary of all rows, optionally for lines matching '
           '`line` and restricted to `columns`.', get_fit_table,
           {'type': 'object', 'properties': {
               'x': {'type': 'integer'}, 'y': {'type': 'integer'},
               'line': {'type': 'string'},
               'columns': {'type': 'array', 'items': {'type': 'string'}},
               'max_rows': {'type': 'integer'}}},
           title='Get fit table'))

    # get_screenshot ------------------------------------------------------------------
    def get_screenshot(panel='window'):
        return get_screenshot_inner(viewer, panel)
    T(Tool('get_screenshot', 'A picture of what the user is looking at: the whole window, the '
           'cube view, the spectrum view, or the Workbench panel.', get_screenshot,
           {'type': 'object', 'properties': {
               'panel': {'type': 'string', 'enum': ['window', 'cube', 'spectrum', 'workbench']}}},
           title='Screenshot'))

    # resources -------------------------------------------------------------------------
    server.add_resource(Resource('hypercube://guide', 'HyperCube agent guide',
                                 'How HyperCube works, its conventions, workflows and pitfalls. '
                                 'Read before acting.',
                                 lambda: GUIDE_PATH.read_text() if GUIDE_PATH.exists()
                                 else 'AGENT_GUIDE.md is missing from this installation.'))
    server.add_resource(Resource('hypercube://state', 'Current state',
                                 'Same as the get_state tool.',
                                 lambda: __import__('json').dumps(get_state(), indent=1,
                                                                  default=hca._json_default),
                                 mime_type='application/json'))
    register_actions(server, viewer)
    return server


# ═════════════════════════════════════════════════════════════════════════════
# Stage 2 — action tools
# ═════════════════════════════════════════════════════════════════════════════
# Rules (HyperCube_Agent_SPEC.md):
#  * act on STATE through the functions the GUI's own buttons use, so the
#    window updates exactly as if the user had done it;
#  * a structural model change (add/remove a region or line) reaches the
#    active model, the base template and every per-spaxel override — the same
#    consistency the GUI's delete buttons keep — so a lock/unlock cannot
#    silently drop what the agent added;
#  * nothing slow or file-writing happens without the user's yes (`_ask`);
#  * while a cube-fit job runs, state-changing tools refuse.

_JOBS = {}            # id -> {'kind', 'state', 'started', 'ended', 'error', 'result'}


def _busy():
    return any(j['state'] == 'running' for j in _JOBS.values())


def _guard(viewer, model_edit=False):
    if _busy():
        raise ToolError('A cube fit is running (see get_job). Wait for it to finish.')
    if model_edit and getattr(viewer, '_edit_spaxel', None) is not None:
        raise ToolError('The user is editing a single spaxel (the model schema is locked). '
                        'Ask them to finish or cancel that edit first.')


def _ask(viewer, title, message):
    """Yes/No from the USER (never from the agent). Tests replace
    viewer._agent_ask."""
    fn = getattr(viewer, '_agent_ask', None)
    if fn is not None:
        return bool(fn(title, message))
    from PyQt5.QtWidgets import QMessageBox
    box = QMessageBox(QMessageBox.Question, f'Agent request — {title}', message,
                      QMessageBox.Yes | QMessageBox.No, viewer)
    box.setInformativeText('An AI agent connected through Support → Agent Server is asking.')
    box.setDefaultButton(QMessageBox.No)
    return box.exec_() == QMessageBox.Yes


_KEEP_IN_FRONT = ('support', 'agent_log')


def _fpw(viewer):
    """The Fit Parameters window, created and its Workbench open — but never
    pulled in front of the agent's own terminal or log (the user is talking to
    the agent there); the watch layer flashes the tab label instead."""
    if getattr(viewer, 'fit_params_dock', None) is None:
        viewer._init_fit_params_dock()
    wb = getattr(viewer, 'workbench', None)
    front = wb.key_of(wb.currentWidget()) if wb is not None and wb.currentWidget() is not None else None
    if front in _KEEP_IN_FRONT:
        viewer._expand_workbench()
    else:
        viewer._show_fit_dock()
    return viewer.fit_params_window


def _show_spaxel(viewer, x, y):
    viewer.current_spaxel = (x, y)
    viewer.update_spectrum_panel(viewer.get_spectrum_at_spaxel(x, y))
    if getattr(viewer, 'red_rect', None) is not None:
        viewer._place_spaxel_box(viewer.red_rect, x, y)
        viewer.red_rect.set_visible(True)
    try:
        viewer.update_spaxel_overlay(x, y)
    except Exception:
        pass
    if viewer.fit_params_window is not None:
        try:
            viewer.update_buttons(x, y)
        except Exception:
            pass
    viewer.canvas.draw_idle()


def _select(viewer, x, y, lock=True):
    """What a click + L does: show the spaxel and lock it, so the user's mouse
    cannot move the selection out from under the agent."""
    g, d = _cube(viewer)
    x, y = _xy(d, x, y)
    if getattr(viewer, 'locked', False):
        viewer._toggle_spaxel_lock()          # unlock (GUI: back to the base model)
    _show_spaxel(viewer, x, y)
    if lock and not viewer.locked:
        viewer._toggle_spaxel_lock()
    return x, y


def _here(viewer):
    """The spaxel to work on: the current one, else the white-light peak."""
    g, d = _cube(viewer)
    cs = getattr(viewer, 'current_spaxel', None)
    if cs:
        return int(cs[0]), int(cs[1])
    wl = _white_light(d)
    iy, ix = np.unravel_index(np.nanargmax(np.where(np.isfinite(wl), wl, -np.inf)), wl.shape)
    return _select(viewer, int(ix), int(iy))


def _strip(frame):
    frame = frame.copy()
    for c in ('lineactor', 'curveactor'):
        if c in frame.columns:
            frame[c] = None
    return frame


def _redraw_model(viewer):
    """Rebuild the Fit Parameters cards and redraw the initial-guess model on
    the current spaxel's spectrum."""
    g = _G(viewer)
    g.df_cont = _strip(g.df_cont).reset_index(drop=True)
    g.df = _strip(g.df).reset_index(drop=True)
    x, y = _here(viewer)
    fpw = _fpw(viewer)
    viewer.update_spectrum_panel(viewer.get_spectrum_at_spaxel(x, y))   # clears old curves
    fpw.rebuild_fit_panel(show_fit=False, x=x, y=y)
    for rid in np.unique(np.int64(g.df_cont['region_ID'])) if len(g.df_cont) else []:
        try:
            viewer.rebuild_plot(region_ID=int(rid), from_file=False, show_init=True,
                                show_fit=False, x=x, y=y)
        except Exception as e:                 # a drawing problem must not undo the edit
            print(f'agent: redraw of region {rid} failed: {e}')
    viewer.spectrum_canvas.draw_idle()
    try:
        viewer._refresh_workbench_status()
    except Exception:
        pass


def _everywhere(g, fn, which):
    """Apply fn(frame) -> frame to the active `which` ('df' / 'df_cont'), the
    base template and every per-spaxel override."""
    setattr(g, which, fn(getattr(g, which)))
    base = getattr(g, 'base_' + which, None)
    if isinstance(base, pd.DataFrame):
        setattr(g, 'base_' + which, fn(base))
    for ov in (getattr(g, 'spaxel_overrides', {}) or {}).values():
        if isinstance(ov.get(which), pd.DataFrame):
            ov[which] = fn(ov[which])


def _append(row):
    def fn(frame):
        new = pd.DataFrame([row])
        return new if frame is None or len(frame) == 0 else pd.concat([frame, new], ignore_index=True)
    return fn


def _kms_to_wl(kms, lam):
    return float(kms) / hca_C * float(lam)


hca_C = 299792.458


def _region_at(g, lam):
    if not len(g.df_cont):
        return None
    for _, r in g.df_cont.iterrows():
        if float(r['x1']) <= lam <= float(r['x2']):
            return int(r['region_ID'])
    return None


def _baseline_at(g, rid, lam):
    r = g.df_cont[np.int64(g.df_cont['region_ID']) == rid].iloc[0]
    try:
        return float(r['Slope_0']) * lam + float(r['Intercept_0'])
    except (TypeError, ValueError):
        return 0.0


def _model_summary(g):
    out = []
    for _, r in g.df_cont.iterrows():
        rid = int(r['region_ID'])
        lines = g.df[np.int64(g.df['region_ID']) == rid] if len(g.df) else g.df
        out.append({'region': rid + 1, 'x1': _f(r['x1'], 7), 'x2': _f(r['x2'], 7),
                    'type': r.get('cont_type') or 'linear',
                    'lines': [{'name': l['Line_Name'], 'rest': _f(l['Rest Wavelength'], 7),
                               'centroid': _f(l['Centroid_0'], 7),
                               'sigma_kms': _f(float(l['Sigma_0']) / float(l['Centroid_0']) * hca_C, 4),
                               'amp': _f(l['Amp_0']),
                               'kgroup': (l.get('kgroup') or None) if isinstance(l.get('kgroup'), str) else None,
                               'constraints': [c for c in (l.get('constraints') if isinstance(l.get('constraints'), (list, tuple, np.ndarray)) else []) if c]}
                              for _, l in lines.iterrows()]})
    return out


# ── undo (Stage 4) ──────────────────────────────────────────────────────────
# Undoable steps snapshot the model state first. A step that fails part-way is
# rolled back to its snapshot, so every agent action is all-or-nothing.
UNDOABLE = ('set_source', 'add_continuum_region', 'add_line', 'remove_line', 'remove_region',
            'smart_constraints', 'fit_spaxel', 'set_line_parameter', 'set_snr_gate',
            'set_constraints', 'set_kinematic_group', 'mask_spaxels', 'add_stellar_continuum')
UNDO_DEPTH = 30
_UNDO = []            # [{'tool', 'args', 'snap', 'journal_index'}]


def _snapshot(viewer):
    g = _G(viewer)
    cp = lambda f: _strip(f) if isinstance(f, pd.DataFrame) else f          # noqa: E731
    return {'df_obs': g.df_obs.copy(deep=True), 'df': cp(g.df), 'df_cont': cp(g.df_cont),
            'base_df': cp(getattr(g, 'base_df', None)), 'base_df_cont': cp(getattr(g, 'base_df_cont', None)),
            'spaxel_overrides': {k: {'df': cp(v['df']), 'df_cont': cp(v['df_cont'])}
                                 for k, v in (getattr(g, 'spaxel_overrides', {}) or {}).items()},
            'df_fit': g.df_fit.copy(deep=True) if isinstance(g.df_fit, pd.DataFrame) else g.df_fit,
            'snr_map': (None if getattr(g, 'snr_map', None) is None else np.array(g.snr_map, copy=True)),
            'snr_value': getattr(g, 'snr_value', 0),
            'spaxel_mask': (None if getattr(viewer, '_spaxel_mask', None) is None
                            else np.array(viewer._spaxel_mask, copy=True)),
            'current_spaxel': getattr(viewer, 'current_spaxel', None),
            'locked': bool(getattr(viewer, 'locked', False))}


def _restore(viewer, snap):
    g = _G(viewer)
    for k in ('df_obs', 'df', 'df_cont', 'base_df', 'base_df_cont', 'spaxel_overrides', 'df_fit'):
        v = snap[k]
        setattr(g, k, v.copy(deep=True) if isinstance(v, pd.DataFrame) else
                ({kk: {'df': vv['df'].copy(deep=True), 'df_cont': vv['df_cont'].copy(deep=True)}
                  for kk, vv in v.items()} if k == 'spaxel_overrides' else v))
    g.snr_map, g.snr_value = snap.get('snr_map', getattr(g, 'snr_map', None)), snap.get('snr_value', 0)
    try:
        viewer.set_snr_contour_visible(bool(g.snr_value))
    except Exception:
        pass
    if 'spaxel_mask' in snap:
        viewer._spaxel_mask = viewer._spaxel_mask_saved = snap['spaxel_mask']
        try:
            viewer._sync_mask_hud()
            viewer.redraw_current_image()
        except Exception:
            pass
    viewer.locked = snap['locked']
    if hasattr(viewer, 'red_rect'):
        viewer.red_rect.set_edgecolor('#ef4444' if viewer.locked else '#f59e0b')
    cs = snap['current_spaxel']
    if viewer.fit_params_window is not None:
        viewer.fit_params_window.sync_obs_buttons()
    if cs is not None and getattr(g, 'FITS_DATA', None) is not None:
        _show_spaxel(viewer, int(cs[0]), int(cs[1]))
    if len(g.df_cont):
        _redraw_model(viewer)
    elif viewer.fit_params_window is not None:
        viewer.fit_params_window.rebuild_fit_panel(show_fit=False)
    try:
        viewer.fit_params_window.refresh_displayed_map()
    except Exception:
        pass


def _undoable(server, viewer, name, fn, on_gui):
    def gui(f):
        return f() if on_gui or server.call_on_gui is None else server.call_on_gui(f, 30)

    def wrapped(**args):
        snap = gui(lambda: _snapshot(viewer))
        try:
            out = fn(**args)
        except Exception:
            gui(lambda: _restore(viewer, snap))      # all-or-nothing
            raise
        _UNDO.append({'tool': name, 'args': args, 'snap': snap,
                      'journal_index': len(server.journal)})
        del _UNDO[:-UNDO_DEPTH]
        return out
    return wrapped


def undo_last(server, viewer, by='user'):
    """Undo the most recent undoable step (from the agent or the user's Undo
    button). Returns a description; raises ToolError when there is nothing."""
    _guard(viewer)
    if not _UNDO:
        raise ToolError('Nothing to undo.')
    e = _UNDO.pop()
    _restore(viewer, e['snap'])
    j = e['journal_index']
    if 0 <= j < len(server.journal):
        server.journal[j]['undone'] = True
    if by == 'user':
        server.journal.append({'time': __import__('time').strftime('%Y-%m-%d %H:%M:%S'),
                               'tool': 'undo', 'args': {}, 'ok': True, 'by': 'user',
                               'summary': f'user undid {e["tool"]}'})
    return f'Undid {e["tool"]}' + (f' {e["args"]}' if e['args'] else '') + '.'


def can_undo():
    return [e['tool'] for e in _UNDO]


# ── plain-English activity (banner, log) ────────────────────────────────────────
def describe(tool, args):
    a = dict(args or {})
    xy = (f'({a["x"]}, {a["y"]})' if a.get('x') is not None and a.get('y') is not None
          else 'the current spaxel')
    phrases = {
        'get_state': 'reading HyperCube\'s state', 'get_header': 'reading the FITS header',
        'get_spectrum': f'looking at the spectrum of {xy}', 'list_maps': 'listing the maps',
        'get_map': f'looking at the {a.get("name", "white_light").replace("_", " ")} map',
        'list_lines': 'checking the line library', 'get_fit_table': 'reading fit results',
        'get_screenshot': f'looking at your screen ({a.get("panel", "window")})',
        'select_spaxel': f'selecting spaxel {xy}',
        'set_source': 'looking up the redshift in NED' if a.get('resolve_with_ned') else 'setting the source',
        'add_continuum_region': f'adding a continuum region {a.get("x1", 0):g}–{a.get("x2", 0):g}',
        'add_line': f'adding a line at rest {a.get("rest", 0):g}'
                    + (f' ({a["components"]} components)' if a.get('components', 1) > 1 else ''),
        'remove_line': f'removing {a.get("name", "a line")}',
        'remove_region': f'removing region {a.get("region", "?")}',
        'smart_constraints': f'applying Smart Constraints ({a.get("scenario", "quiescent")})',
        'fit_spaxel': f'fitting {xy}', 'fit_cube': 'asking to fit the cube',
        'get_job': 'checking the cube fit', 'save_fit': 'asking to save the fit',
        'save_session': 'asking to save the session', 'undo': 'undoing its last change',
        'get_journal': 'reading its journal',
        'list_sky_layers': 'listing the sky layers',
        'add_sky_layer': f'fetching {a.get("survey", "a survey")} as a sky layer',
        'set_sky_layer': f'adjusting the {a.get("layer", "")} layer'
                         + (f' to {a["opacity_pct"]:g}% opacity' if a.get('opacity_pct') is not None else ''),
        'remove_sky_layer': f'removing the {a.get("layer", "")} layer',
        'set_line_parameter': (f'pinning σ of {a.get("line", "")} at the instrumental width'
                               if a.get('at_instrument') else
                               f'setting {a.get("parameter", "")} of {a.get("line", "")}'),
        'set_snr_gate': (f'setting the S/N gate to {a.get("threshold", 0):g}' if a.get('threshold', 0) > 0
                         else 'turning the S/N gate off'),
        'rectify': 'asking to Rectify bad fits',
        'set_constraints': f'setting constraints on {a.get("line", "")}',
        'set_kinematic_group': f'grouping {", ".join(a.get("lines", []))} into {a.get("group") or "no group"}',
        'mask_spaxels': 'clearing the spaxel mask' if a.get('clear') else 'masking spaxels',
        'self_sky': ('reverting the self-sky subtraction' if a.get('revert') else
                     'previewing the self-sky pool' if a.get('preview') else 'asking to subtract the self-sky'),
        'add_stellar_continuum': 'fitting a pPXF stellar continuum',
        'fit_stellar_cube': 'asking to fit stellar kinematics in every spaxel',
        'add_catalog_layer': f'querying {a.get("catalog", "a catalog")} in the field',
        'get_catalog_sources': 'reading catalog sources'}
    return phrases.get(tool, tool.replace('_', ' '))


# ── Sky Layers (imaging around the cube) ─────────────────────────────────────────
def _sky_presets():
    import HyperCube_Sky as hcsky
    return [{'name': n, 'hips_id': h} for n, h, _f in hcsky.PRESETS]


def _sky_resolve_survey(survey):
    """A preset name (loosely: 'panstarrs', 'Pan-STARRS colour', 'dss') or a HiPS ID
    ('CDS/P/PanSTARRS/DR1/color-z-zg-g')."""
    import HyperCube_Sky as hcsky
    key = re.sub(r'[^a-z0-9]', '', survey.lower())
    if '/' in survey:
        hit = next((p for p in hcsky.PRESETS if p[1].lower() == survey.lower()), None)
        return (hit[0], hit[1], hit[2]) if hit else (survey.rsplit('/', 1)[-1], survey, None)
    hits = [p for p in hcsky.PRESETS if key and key in re.sub(r'[^a-z0-9]', '', p[0].lower())]
    if len(hits) == 1:
        return hits[0]
    names = ', '.join(p[0] for p in hcsky.PRESETS)
    raise ToolError((f'{survey!r} matches several surveys: {", ".join(h[0] for h in hits)}.' if hits else
                     f'Unknown survey {survey!r}.') + f' Presets: {names}; or pass a HiPS ID '
                    '(e.g. CDS/P/SDSS9/color).')


def _sky_layer_info(viewer, layer):
    stack = viewer.sky.layers
    d = {'id': layer.id, 'name': getattr(layer, 'name', 'cube'), 'kind': layer.kind,
         'opacity_pct': round(100 * float(getattr(layer, 'opacity', 1.0))),
         'visible': bool(getattr(layer, 'visible', True)),
         'position_from_top': len(stack) - 1 - stack.index(layer)}
    src = getattr(layer, 'source', None) or {}
    if src.get('id'):
        d['source'] = src.get('id')
    if layer.kind == 'catalog':
        d['n_sources'] = len(layer)
    return d


def _sky_find(viewer, layer):
    s = str(layer).strip()
    if s.lower() == 'cube':
        return viewer.sky.cube
    hit = viewer.sky.get(s)
    if hit is None:
        key = s.lower()
        hits = [l for l in viewer.sky.layers if key in str(getattr(l, 'name', '')).lower()]
        if len(hits) == 1:
            hit = hits[0]
        elif len(hits) > 1:
            raise ToolError(f'{layer!r} matches several layers; use its id from list_sky_layers.')
    if hit is None:
        raise ToolError(f'No sky layer {layer!r}. Call list_sky_layers.')
    return hit


def _sky_refresh(viewer):
    viewer._render_sky_layers()
    viewer._sky_refresh_rows()


def register_sky(server: hca.McpServer, viewer):
    T = server.add_tool
    import threading

    def list_sky_layers():
        _cube(viewer)
        return json_text({'layers_top_first': [_sky_layer_info(viewer, l)
                                               for l in reversed(viewer.sky.layers)],
                          'presets': _sky_presets(),
                          'note': 'A new layer goes on top of the cube (as in Aladin); lower its '
                                  'opacity, or put it below_cube, to see the cube.'})
    T(Tool('list_sky_layers', 'The sky layers in the cube view (imaging/catalogs around the cube), '
           'top first, with opacity, plus the preset surveys add_sky_layer accepts.',
           list_sky_layers, title='List sky layers'))

    def add_sky_layer(survey, opacity_pct=100, position='top', resolution='native'):
        if not 0 <= opacity_pct <= 100:
            raise ToolError('opacity_pct is 0–100.')
        name, hips_id, fmt = _sky_resolve_survey(survey)
        box, done = {}, threading.Event()

        def start():
            _guard(viewer)
            _cube(viewer)
            viewer._add_hips_layer(hips_id, name, fmt=fmt, resolution=resolution,
                                   on_done=lambda lay: (box.setdefault('layer', lay), done.set()),
                                   on_fail=lambda msg: (box.setdefault('error', msg), done.set()))
        server.call_on_gui(start, 30) if server.call_on_gui else start()
        if not done.wait(180):
            raise ToolError(f'{name}: the survey service did not answer within 3 minutes; the layer '
                            'may still appear. Check list_sky_layers before retrying.')
        if 'error' in box:
            raise ToolError(f'{name}: {box["error"]}')
        lay = box['layer']

        def finish():
            if position == 'below_cube':
                viewer.sky.remove(lay.id)
                viewer.sky.add(lay, where='below_cube')
                _sky_refresh(viewer)
            viewer._sky_set_opacity(lay.id, int(round(opacity_pct)))
            return _sky_layer_info(viewer, lay)
        info = server.call_on_gui(finish, 30) if server.call_on_gui else finish()
        ny, nx = lay.data.shape[:2]
        return [text(f'Added {name} ({hips_id}) {"on top of" if position == "top" else "below"} the '
                     f'cube at {opacity_pct:g}% opacity: {nx}×{ny} px'
                     + (', colour.' if lay.is_rgb else '.')), json_text(info)]
    T(Tool('add_sky_layer', 'Fetch an all-sky survey (HiPS) around the cube and add it as a sky '
           'layer in the cube view. survey: a preset name (Pan-STARRS colour, DSS2 colour, AllWISE '
           'colour, HST I-band, …) or a HiPS ID. position "top" (default, as the GUI does) or '
           '"below_cube". Waits for the download (seconds to a minute).',
           add_sky_layer, {'type': 'object', 'properties': {
               'survey': {'type': 'string'},
               'opacity_pct': {'type': 'number', 'description': '0–100, default 100'},
               'position': {'type': 'string', 'enum': ['top', 'below_cube']},
               'resolution': {'type': 'string', 'enum': ['native', 'cube'],
                              'description': "native = the survey's own pixels (default)"}},
               'required': ['survey']},
           readonly=False, visible=True, title='Add sky layer', timeout=200, on_gui=False))

    def set_sky_layer(layer, opacity_pct=None, visible=None, move=None):
        _guard(viewer)
        lay = _sky_find(viewer, layer)
        if opacity_pct is not None:
            if not 0 <= opacity_pct <= 100:
                raise ToolError('opacity_pct is 0–100.')
            viewer._sky_set_opacity(lay.id, int(round(opacity_pct)))
        if visible is not None:
            viewer._sky_set_visible(lay.id, bool(visible))
        if move in ('up', 'down'):
            viewer._sky_move(lay.id, 1 if move == 'up' else -1)
        viewer._sky_refresh_rows()
        return json_text(_sky_layer_info(viewer, lay))
    T(Tool('set_sky_layer', 'Change a sky layer: opacity (0–100 %), visibility, or move it one '
           'place up/down the stack. layer: its id, part of its name, or "cube".',
           set_sky_layer, {'type': 'object', 'properties': {
               'layer': {'type': 'string'}, 'opacity_pct': {'type': 'number'},
               'visible': {'type': 'boolean'}, 'move': {'type': 'string', 'enum': ['up', 'down']}},
               'required': ['layer']},
           readonly=False, visible=True, title='Set sky layer'))

    def remove_sky_layer(layer):
        _guard(viewer)
        lay = _sky_find(viewer, layer)
        if lay.kind == 'cube':
            raise ToolError('The cube itself cannot be removed.')
        viewer._sky_remove(lay.id)
        return f'Removed {lay.name}.'
    T(Tool('remove_sky_layer', 'Remove a sky layer (not the cube).', remove_sky_layer,
           {'type': 'object', 'properties': {'layer': {'type': 'string'}}, 'required': ['layer']},
           readonly=False, visible=True, title='Remove sky layer'))


# ── refining a fit: bounds / fixing, the S/N gate, Rectify ────────────────────────
def _lines_named(g, line):
    names = g.df['Line_Name'].astype(str)
    if str(line).lower() in ('all', '*'):
        return list(names)
    if line in set(names):
        return [line]
    hits = [n for n in names if str(line).lower() in n.lower()]
    if not hits:
        raise ToolError(f'No line {line!r}. Lines: {", ".join(names)}.')
    if len(hits) > 1 and not any(n.lower() == str(line).lower() for n in hits):
        raise ToolError(f'{line!r} matches {", ".join(hits)}; name one, or use line="all".')
    return [next((n for n in hits if n.lower() == str(line).lower()), hits[0])]


def _sigma_inst_kms(g):
    R = _f(g.df_obs.loc[0, 'resolvingpower']) if len(g.df_obs) else None
    if not R or R <= 0:
        raise ToolError('The resolving power R is not set (status bar "R:"), so the instrumental '
                        'width is unknown. Ask the user to set it.')
    return hca_C / (R * 2.3548)


def _fpw_maps(viewer):
    for o in (_fpw_or_none(viewer), viewer):
        f = getattr(o, '_rectify_available_maps', None)
        if f is not None:
            return f() or []
    return []


def register_refine(server: hca.McpServer, viewer):
    T = server.add_tool

    # bounds / fixing ------------------------------------------------------------------
    def set_line_parameter(line, parameter, value=None, min=None, max=None, fix=False,
                           at_instrument=False):
        _guard(viewer, model_edit=True)
        g, _d = _cube(viewer)
        if not len(g.df):
            raise ToolError('The model has no lines yet.')
        names = _lines_named(g, line)
        z = _z(g)
        col = {'amp': 'Amp_0', 'velocity': 'Centroid_0', 'sigma': 'Sigma_0'}[parameter]
        if at_instrument:
            if parameter != 'sigma':
                raise ToolError('at_instrument applies to parameter="sigma" only.')
            value, fix = _sigma_inst_kms(g), True
        if fix and value is None:
            raise ToolError('fix=True needs a value (or at_instrument=True for sigma).')
        if all(v is None for v in (value, min, max)):
            raise ToolError('Give a value, min and/or max (or fix / at_instrument).')

        def conv(row, v):
            """Tool units (km/s for velocity & sigma, flux for amp) -> model units."""
            if v is None:
                return None
            if parameter == 'amp':
                return float(v)
            if parameter == 'velocity':
                return float(row['Rest Wavelength']) * (1 + z) * (1 + float(v) / hca_C)
            return _kms_to_wl(float(v), float(row['Centroid_0']))

        changed = []

        def fn(frame):
            frame = frame.copy()
            for i in frame.index[frame['Line_Name'].astype(str).isin(names)]:
                row = frame.loc[i]
                v, lo, hi = conv(row, value), conv(row, min), conv(row, max)
                if fix:
                    eps = abs(v) * 1e-6 or 1e-12          # a pinned parameter (bounds ±1 ppm)
                    lo, hi = v - eps, v + eps
                if v is not None:
                    frame.at[i, col] = v
                if lo is not None:
                    frame.at[i, col + '_lowlim'] = lo
                if hi is not None:
                    frame.at[i, col + '_highlim'] = hi
                cur = float(frame.at[i, col])
                L, H = float(frame.at[i, col + '_lowlim']), float(frame.at[i, col + '_highlim'])
                if L > H:
                    raise ToolError(f'{row["Line_Name"]}: min is above max.')
                if not (L <= cur <= H):                  # keep the start inside its bounds
                    frame.at[i, col] = float(np.clip(cur, L, H))
            return frame
        _everywhere(g, fn, 'df')
        _redraw_model(viewer)
        unit = 'km/s' if parameter != 'amp' else 'flux units'
        what = (f'fixed at {value:.4g} {unit}' + (' (instrumental σ from R)' if at_instrument else '')
                if fix else ', '.join(f'{k} {v:.4g}' for k, v in
                                      (('start', value), ('min', min), ('max', max)) if v is not None)
                + f' {unit}')
        return [text(f'{parameter} of {", ".join(names)}: {what}. Applies to the template and every '
                     'per-spaxel override; refit to use it.'), json_text(_model_summary(g))]
    T(Tool('set_line_parameter',
           'Set the start value and/or bounds of a line parameter, or fix it. parameter: "sigma" '
           '(observed dispersion, km/s), "velocity" (km/s from systemic at the current z) or "amp" '
           '(flux units). line: a line name or "all". fix=True pins it at value; at_instrument=True '
           '(sigma only) pins σ at the instrumental width from R — for unresolved lines at low R.',
           set_line_parameter, {'type': 'object', 'properties': {
               'line': {'type': 'string'},
               'parameter': {'type': 'string', 'enum': ['sigma', 'velocity', 'amp']},
               'value': {'type': 'number'}, 'min': {'type': 'number'}, 'max': {'type': 'number'},
               'fix': {'type': 'boolean'}, 'at_instrument': {'type': 'boolean'}},
               'required': ['line', 'parameter']},
           readonly=False, visible=True, title='Set line parameter'))

    # S/N gate ------------------------------------------------------------------------
    def set_snr_gate(threshold, lines=None):
        _guard(viewer, model_edit=True)
        g, d = _cube(viewer)
        if threshold <= 0:
            # Back to the load-time state ("every spaxel passes"). Keeping the old
            # map with a 0 cut would still drop spaxels whose S/N is NaN.
            g.snr_map = np.full(d.shape[1:], 1e8)
            g.snr_value = 0.0
            viewer.set_snr_contour_visible(False)
            viewer.redraw_current_image()
            return 'S/N gate off: every spaxel will be fitted (Mask Spaxels still applies).'
        if not len(g.df):
            raise ToolError('The S/N gate is measured at the model\'s lines; add lines first.')
        names = list(g.df['Line_Name'].astype(str)) if not lines else \
            [n for l in lines for n in _lines_named(g, l)]
        cens = [float(c) for c in g.df.loc[g.df['Line_Name'].astype(str).isin(names), 'Centroid_0']]
        fpw = _fpw(viewer)
        maps = fpw._snr_per_line_maps(cens)
        with np.errstate(all='ignore'):
            combined = np.nanmax(np.stack(maps), axis=0)
        g.snr_map, g.snr_value = combined, float(threshold)
        g.invalidate_snr_cache('S/N gate set by the agent')
        viewer.set_snr_contour_visible(True)
        viewer.redraw_current_image()
        gate = fpw.fit_gate()
        n_pass = int(np.count_nonzero(gate)) if gate is not None else int(d.shape[1] * d.shape[2])
        return [text(f'S/N gate: a spaxel is fitted when ANY of {", ".join(names)} has S/N ≥ '
                     f'{threshold:g}. {n_pass} of {d.shape[1] * d.shape[2]} spaxels pass (with Mask '
                     'Spaxels applied). Shown as the red contour. Refit to apply.'),
                json_text({'threshold': threshold, 'lines': names, 'spaxels_pass': n_pass,
                           'snr_median': _f(np.nanmedian(combined)),
                           'snr_p90': _f(np.nanpercentile(combined, 90))})]
    T(Tool('set_snr_gate', 'The pre-fit S/N gate: only spaxels where ANY of the given lines (default: '
           'every line in the model) has S/N ≥ threshold are fitted by fit_cube / rectify. Same S/N '
           'measurement as Mask Spaxels → S/N. threshold ≤ 0 turns the gate off. Reports how many '
           'spaxels pass.', set_snr_gate, {'type': 'object', 'properties': {
               'threshold': {'type': 'number'},
               'lines': {'type': 'array', 'items': {'type': 'string'}}}, 'required': ['threshold']},
           readonly=False, visible=True, title='Set S/N gate', timeout=300))

    # Rectify -------------------------------------------------------------------------
    def rectify(criteria=None, mode='any', include_failed=True, neighbours=3, radius=3,
                max_passes=5, never_worse=True):
        _guard(viewer)
        g, _d = _cube(viewer)
        df_fit = _fit_frame(g)
        if df_fit is None or not len(df_fit):
            raise ToolError('There is no cube fit to repair. Run fit_cube first.')
        import HyperCube_Quality as hcq
        fpw = _fpw(viewer)
        maps = _fpw_maps(viewer)
        labels = [m['label'] for m in maps]
        sel, qual = None, []
        for c in criteria or []:
            key = str(c.get('map', '')).lower()
            hits = [m for m in maps if key and key in m['label'].lower()]
            exact = [m for m in hits if m['label'].lower() == key]
            if len(exact) == 1 or len(hits) == 1:
                m = (exact or hits)[0]
            else:
                raise ToolError((f'map {c.get("map")!r} matches several: {", ".join(h["label"] for h in hits[:8])}'
                                 if hits else f'no map {c.get("map")!r}') + '. Maps: ' + '; '.join(labels[:40]))
            op = c.get('op', m['default_op'])
            if op not in ('>', '<', 'abs>', 'abs<'):
                raise ToolError(f'op must be one of > < abs> abs< (got {op!r}).')
            thr = float(c['threshold'])
            hit = fpw._rectify_flagged(m['values'], op, thr)
            sel = hit if sel is None else (sel & hit if mode == 'all' else sel | hit)
            if m['label'].startswith('Quality: '):
                base = next((q for q in hcq.default_criteria()
                             if q.label == m['label'][len('Quality: '):]), None)
                if base is not None:
                    qual.append(hcq.replace(base, threshold=thr, op=op, enabled=True))
        flagged = set() if sel is None else set(sel)
        per = df_fit.drop_duplicates(subset=['spaxel_x', 'spaxel_y'])
        q = pd.to_numeric(per.get('qa_core_cont_ratio', pd.Series(np.nan, index=per.index)), errors='coerce')
        failed = {(int(x), int(y)) for x, y, v in zip(per['spaxel_x'], per['spaxel_y'], q)
                  if not np.isfinite(v)}
        flagged = (flagged | failed) if include_failed else (flagged - failed)
        gate = fpw.fit_gate()
        flagged = {xy for xy in flagged if fpw._gate_allows(gate, *xy)}
        if not flagged:
            raise ToolError('No spaxels are flagged by these criteria (after the S/N gate).')
        crit = qual or hcq.default_criteria()
        if not _ask(viewer, 'Rectify',
                    f'Re-fit {len(flagged)} flagged spaxel{"s" if len(flagged) != 1 else ""}, seeded from '
                    f'good neighbours (up to {max_passes} passes)?\n\nThis can take minutes and '
                    'replaces their rows in the cube fit in memory (nothing is written to disk).'):
            raise ToolError('The user declined Rectify.')
        jid = f'job{len(_JOBS) + 1}'
        job = _JOBS[jid] = {'kind': 'rectify', 'state': 'running', 'started': __import__('time').time(),
                            'ended': None, 'error': None, 'spaxels_planned': len(flagged)}
        from PyQt5.QtCore import QTimer

        def run():
            import time as _t
            try:
                fpw.fit_cube(refit=True, bad_spaxels_override=flagged, criteria=crit,
                             seeds_k=int(neighbours), radius_cap=int(radius),
                             max_passes=int(max_passes), never_worse=bool(never_worse))
                job['state'] = 'done'
            except Exception as e:
                job['state'], job['error'] = 'error', f'{type(e).__name__}: {e}'
            job['ended'] = _t.time()
        QTimer.singleShot(0, run)
        return (f'Started Rectify {jid} on {len(flagged)} spaxels ({len(flagged & failed)} failed fits). '
                f'Poll get_job("{jid}").')
    T(Tool('rectify', 'Re-fit bad spaxels seeded from good neighbours (Fit → Rectify Bad Fits). '
           'criteria: [{"map": <label from list_maps, e.g. "Quality: Core / continuum ratio" or '
           '"Ha σ">, "op": ">"|"<"|"abs>"|"abs<", "threshold": n}], combined by mode any/all; '
           'include_failed also re-fits spaxels whose fit failed. Quality criteria also decide which '
           'neighbours are good enough to seed (default: core/continuum ratio ≤ 2). Asks the user; '
           'runs as a job — poll get_job.', rectify, {'type': 'object', 'properties': {
               'criteria': {'type': 'array', 'items': {'type': 'object', 'properties': {
                   'map': {'type': 'string'}, 'op': {'type': 'string'},
                   'threshold': {'type': 'number'}}, 'required': ['map', 'threshold']}},
               'mode': {'type': 'string', 'enum': ['any', 'all']},
               'include_failed': {'type': 'boolean'}, 'neighbours': {'type': 'integer'},
               'radius': {'type': 'integer'}, 'max_passes': {'type': 'integer'},
               'never_worse': {'type': 'boolean'}}},
           readonly=False, visible=True, title='Rectify', timeout=900))


# ── constraints, masks, self-sky, stellar continua, catalogs ─────────────────────
def _channel_map(g, w0, w1, sidebands=()):
    import HyperCube_SelfSky as hcss
    base = g.SELFSKY_ORIG_CUBE if getattr(g, 'SELFSKY_ORIG_CUBE', None) is not None else g.FITS_DATA
    try:
        return hcss.channel_map(base, g.wavelengths, float(w0), float(w1),
                                [tuple(map(float, sb)) for sb in (sidebands or ())])
    except ValueError as e:
        raise ToolError(f'channel map {w0}–{w1}: {e}')


def _pick_map(viewer, name):
    maps = _fpw_maps(viewer)
    key = str(name).lower()
    hits = [m for m in maps if key in m['label'].lower()]
    exact = [m for m in hits if m['label'].lower() == key]
    if len(exact) == 1 or len(hits) == 1:
        return (exact or hits)[0]
    labels = '; '.join(m['label'] for m in (hits or maps)[:40])
    raise ToolError((f'map {name!r} matches several: ' if hits else f'no map {name!r}. Maps: ') + labels
                    if maps else 'There are no fit maps yet (fit the cube first), so only "white_light" '
                    'and "channel_map" criteria are available.')


def _field_from_values(shape, values):
    f = np.full(shape, np.nan)
    for (x, y), v in values.items():
        if 0 <= y < shape[0] and 0 <= x < shape[1]:
            f[y, x] = v
    return f


def _criterion_field(viewer, g, c):
    """(field (ny, nx), label) for one mask / veto criterion."""
    kind = c.get('source') or ('map' if c.get('map') else None)
    ny, nx = g.FITS_DATA.shape[-2:]
    if kind == 'white_light':
        import HyperCube_SelfSky as hcss
        base = g.SELFSKY_ORIG_CUBE if getattr(g, 'SELFSKY_ORIG_CUBE', None) is not None else g.FITS_DATA
        return hcss.white_light(base, step=max(1, base.shape[0] // 400)), 'white light'
    if kind == 'channel_map':
        if c.get('wave_min') is None or c.get('wave_max') is None:
            raise ToolError('a channel_map criterion needs wave_min and wave_max (observed, cube unit).')
        return (_channel_map(g, c['wave_min'], c['wave_max'], c.get('sidebands')),
                f'chanmap {c["wave_min"]:g}–{c["wave_max"]:g}')
    if kind == 'map':
        m = _pick_map(viewer, c['map'])
        return _field_from_values((ny, nx), m['values']), m['label']
    raise ToolError(f'criterion source must be "map", "white_light" or "channel_map" (got {kind!r}).')


_CRIT_SCHEMA = {'type': 'object', 'properties': {
    'source': {'type': 'string', 'enum': ['map', 'white_light', 'channel_map']},
    'map': {'type': 'string', 'description': 'label (or unique part) from list_maps'},
    'wave_min': {'type': 'number'}, 'wave_max': {'type': 'number'},
    'sidebands': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'number'}},
                  'description': 'continuum windows [[lo, hi], …] subtracted from a channel map'},
    'op': {'type': 'string', 'enum': ['<', '>', 'abs<', 'abs>']},
    'threshold': {'type': 'number'}, 'percent': {'type': 'number'}}}


def _ops_keep(field, op, thr):
    with np.errstate(invalid='ignore'):
        return {'<': field < thr, '>': field > thr, 'abs<': np.abs(field) < thr,
                'abs>': np.abs(field) > thr}[op]


def register_more(server: hca.McpServer, viewer):
    T = server.add_tool

    # constraints between lines -------------------------------------------------------
    def _validate(g):
        """Build the fit parameters exactly as a fit would; return the applier's
        warnings (it prints rather than raising) and any lmfit error."""
        import contextlib
        import io as _io
        import HyperCube_fit as hcf
        buf = _io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                params, *_ = hcf.build_params(_strip(g.df).reset_index(drop=True), _strip(g.df_cont),
                                              _z(g), constraint_applier=g.add_dataframe_constraints_to_params)
                params.valuesdict()
                for p in params.values():
                    if p.expr:
                        p.value                                       # evaluates the expression
        except Exception as e:
            return [f'{type(e).__name__}: {e}']
        return [l.strip() for l in buf.getvalue().splitlines() if 'Warning' in l or 'rror' in l]

    def set_constraints(line, constraints=None, add=None, clear=False):
        _guard(viewer, model_edit=True)
        g, _d = _cube(viewer)
        names = _lines_named(g, line)
        if len(names) != 1:
            raise ToolError('Constraints are per line; name one line.')
        nm = names[0]
        if constraints is None and add is None and not clear:
            raise ToolError('Give constraints (replace all), add (append one), or clear=true.')

        def new_list(cur):
            cur = [c for c in (cur if isinstance(cur, list) else []) if str(c).strip()]
            out = [] if (clear or constraints is not None) else cur
            out += list(constraints or []) + ([add] if add else [])
            if len(out) > 5:
                raise ToolError(f'A line holds at most 5 constraints ({nm} would have {len(out)}).')
            return out + [''] * (5 - len(out))

        def fn(frame):
            frame = frame.copy()
            if 'constraints' not in frame.columns:
                frame['constraints'] = [['', '', '', '', ''] for _ in range(len(frame))]
            col = frame.columns.get_loc('constraints')
            for pos in np.where((frame['Line_Name'].astype(str) == nm).to_numpy())[0]:
                frame.iat[pos, col] = new_list(frame.iat[pos, col])
            return frame
        _everywhere(g, fn, 'df')
        problems = _validate(g)
        if problems:                               # the undo wrapper rolls this back
            raise ToolError(f'{nm}: the constraints do not build: ' + ' | '.join(problems[:5]))
        _redraw_model(viewer)
        cur = g.df.loc[g.df['Line_Name'].astype(str) == nm, 'constraints'].iloc[0]
        return [text(f'Constraints of {nm}: ' + ('; '.join(c for c in cur if c) or 'none')
                     + '. They build into the fit parameters cleanly. Refit to use them.')]
    T(Tool('set_constraints',
           'Constraints between lines, as the GUI writes them (≤5 per line). Syntax: '
           '"param op [factor *] param_[OtherLine]", param ∈ amp, flux, sigma, cen, vel. Examples: '
           '"flux == 2.94 * flux_[[N II] 6548]" (fixed ratio), "flux == 0.44..1.45 * flux_[X]" (range), '
           '"sigma >= sigma_[Ha]", "amp <= 0.33 * amp_[Ha]", "vel == vel_[Ha]" (tie), '
           '"vel == vel_[Ha] +- 300" (window, km/s), "vel <= vel_[Ha] + 300". constraints replaces '
           'the line\'s list, add appends one, clear empties it. Checked by building the fit '
           'parameters; a constraint that does not build is refused.',
           set_constraints, {'type': 'object', 'properties': {
               'line': {'type': 'string'},
               'constraints': {'type': 'array', 'items': {'type': 'string'}},
               'add': {'type': 'string'}, 'clear': {'type': 'boolean'}}, 'required': ['line']},
           readonly=False, visible=True, title='Set constraints'))

    def set_kinematic_group(lines, group):
        _guard(viewer, model_edit=True)
        g, _d = _cube(viewer)
        group = (group or '').upper()
        if group not in ('', 'K1', 'K2', 'K3', 'K4', 'K5'):
            raise ToolError('group is K1–K5, or "" to remove the lines from their group.')
        names = [n for l in lines for n in _lines_named(g, l)]
        fpw = _fpw(viewer)
        g.df.loc[g.df['Line_Name'].astype(str).isin(names), 'kgroup'] = group
        if 'kgroup_ref' in g.df.columns:
            g.df.loc[g.df['Line_Name'].astype(str).isin(names), 'kgroup_ref'] = False
        fpw._sync_kgroup_constraints()               # writes the vel/sigma ties
        synced = g.df

        def fn(frame):
            frame = frame.copy()
            for c in ('kgroup', 'kgroup_ref', 'constraints'):
                if c in frame.columns and c in synced.columns:
                    m = dict(zip(synced['Line_Name'].astype(str), synced[c]))
                    frame[c] = [m.get(str(n), v) for n, v in zip(frame['Line_Name'], frame[c])]
            return frame
        for k in ('base_df',):
            if isinstance(getattr(g, k, None), pd.DataFrame):
                setattr(g, k, fn(getattr(g, k)))
        for ov in (getattr(g, 'spaxel_overrides', {}) or {}).values():
            ov['df'] = fn(ov['df'])
        problems = _validate(g)
        if problems:
            raise ToolError('the kinematic ties do not build: ' + ' | '.join(problems[:5]))
        _redraw_model(viewer)
        grp = g.df.groupby('kgroup')['Line_Name'].apply(list).to_dict()
        return [text(f'{", ".join(names)} → {group or "no group"}. Groups now: '
                     + ('; '.join(f'{k}: {", ".join(v)}' for k, v in grp.items() if k) or 'none')
                     + '. Lines in one group share velocity and (scaled) σ.')]
    T(Tool('set_kinematic_group', 'Put lines in a kinematic group (K1–K5): every line in a group '
           'shares one velocity and dispersion (the GUI\'s K checkboxes). group "" removes them.',
           set_kinematic_group, {'type': 'object', 'properties': {
               'lines': {'type': 'array', 'items': {'type': 'string'}}, 'group': {'type': 'string'}},
               'required': ['lines', 'group']},
           readonly=False, visible=True, title='Set kinematic group'))

    # Mask Spaxels ------------------------------------------------------------------------
    def mask_spaxels(criteria=None, clear=False):
        _guard(viewer)
        g, d = _cube(viewer)
        if clear:
            viewer._spaxel_mask = viewer._spaxel_mask_saved = None
            viewer.clear_mask_preview()
            viewer._sync_mask_hud()
            viewer.redraw_current_image()
            return 'Mask cleared: every spaxel is shown and may be fitted (the S/N gate still applies).'
        if not criteria:
            raise ToolError('Give criteria (spaxels are KEPT where every criterion holds), or clear=true.')
        ny, nx = d.shape[-2:]
        masked = np.zeros((ny, nx), bool)
        labels = []
        for c in criteria:
            if c.get('threshold') is None or c.get('op') is None:
                raise ToolError('each criterion needs op and threshold.')
            field, lab = _criterion_field(viewer, g, c)
            keep = _ops_keep(field, c['op'], float(c['threshold']))
            masked |= np.isfinite(field) & ~keep        # outside a map's domain: not masked
            labels.append(f'{lab} {c["op"]} {c["threshold"]:g}')
        viewer.clear_mask_preview()
        viewer._spaxel_mask = viewer._spaxel_mask_saved = masked
        viewer._sync_mask_hud()
        viewer.redraw_current_image()
        n_keep = int((~masked).sum())
        return (f'Mask applied ({" AND ".join(labels)}): {n_keep} of {nx * ny} spaxels kept; the '
                'masked ones are hidden and excluded from cube fits, Rectify and the stellar fit.')
    T(Tool('mask_spaxels', 'Mask Spaxels → Map criterion: KEEP spaxels where every criterion holds '
           '(AND); the rest are hidden and not fitted. Criterion sources: "map" (any map from '
           'list_maps), "white_light", or "channel_map" (wave_min–wave_max, optional continuum '
           'sidebands). Spaxels outside a fit map\'s domain are kept. For an S/N cut use '
           'set_snr_gate. clear=true removes the mask.',
           mask_spaxels, {'type': 'object', 'properties': {
               'criteria': {'type': 'array', 'items': _CRIT_SCHEMA}, 'clear': {'type': 'boolean'}}},
           readonly=False, visible=True, title='Mask spaxels', timeout=300))

    # Self-Sky ------------------------------------------------------------------------------
    def self_sky(vetoes=None, statistic='median', mode='global', blocks=6, artifact=None,
                 preview=False, revert=False):
        _guard(viewer)
        g, d = _cube(viewer)
        import HyperCube_SelfSky as hcss
        fpw = _fpw(viewer)
        if revert:
            if not g.revert_selfsky():
                return 'No self-sky correction is active.'
            viewer.fits_data = g.FITS_DATA
            viewer.redraw_current_image()
            fpw._selfsky_sync_title()
            return 'Self-sky reverted: the cube and error cube are the originals again (bit-identical).'
        if getattr(g, 'SELFSKY_IN_FILE', None) is not None:
            raise ToolError('This FITS file already has a self-sky subtraction written into it; '
                            'another would subtract the sky twice.')
        if not vetoes:
            raise ToolError('Give vetoes (sky spaxels must pass ALL of them), e.g. '
                            '[{"source": "white_light", "percent": 60}] for the faintest 60%.')
        if statistic not in hcss.STATISTIC_NAMES:
            raise ToolError(f'statistic is one of {", ".join(hcss.STATISTIC_NAMES)} (no mean, by design).')
        wl, live = fpw._selfsky_white_light()
        guard = tuple(sorted(map(float, artifact))) if artifact else None
        masks, labels = [], []
        for v in vetoes:
            src = v.get('source') or ('map' if v.get('map') else None)
            if src == 'white_light' and v.get('percent') is not None:
                masks.append(hcss.faintest_fraction_mask(wl, float(v['percent']) / 100.0, live=live))
                labels.append(f'faintest {v["percent"]:g}% white light')
                continue
            if src == 'channel_map':
                try:
                    hcss.check_veto_window((float(v['wave_min']), float(v['wave_max'])), guard)
                except hcss.VetoWindowOverlap as e:
                    raise ToolError(f'circular veto refused: {e}')
            if v.get('threshold') is None:
                raise ToolError('each veto needs a threshold (or percent for white_light).')
            op = v.get('op', '<')
            field, lab = _criterion_field(viewer, g, v)
            if src == 'map':
                masks.append(fpw._selfsky_veto_from_map(_pick_map(viewer, v['map'])['values'], op,
                                                         float(v['threshold'])))
            else:
                masks.append(hcss.threshold_mask(field, op, float(v['threshold']), live=live))
            labels.append(f'{lab} {op} {v["threshold"]:g}')
        m = hcss.combine_masks(*masks)
        n = int(m.sum())
        if preview or n < hcss.DEFAULT_MIN_SPAXELS:
            viewer.show_sky_region_preview(np.where(live, m.astype(float), np.nan))
            if n < hcss.DEFAULT_MIN_SPAXELS:
                raise ToolError(f'Only {n} spaxels pass every veto (the floor is '
                                f'{hcss.DEFAULT_MIN_SPAXELS}); loosen one. The pool is shown hatched.')
            return (f'Preview: {n} sky spaxels pass {" AND ".join(labels)} '
                    f'({100.0 * n / max(1, int(live.sum())):.0f}% of live); hatched = excluded. Nothing applied.')
        if not _ask(viewer, 'Self-Sky', f'Subtract a sky spectrum ({statistic}, {mode}) built from {n} '
                    f'spaxels that pass: {" AND ".join(labels)}?\n\nThis changes the cube in memory '
                    '(Revert restores it exactly; the FITS file is not touched).'):
            raise ToolError('The user declined the self-sky subtraction.')
        base = g.SELFSKY_ORIG_CUBE if g.SELFSKY_ORIG_CUBE is not None else g.FITS_DATA
        base_sig = g.SELFSKY_ORIG_SIGMA if g.SELFSKY_ORIG_CUBE is not None else g.ERROR_CUBE
        try:
            res = hcss.build_sky(base, m, statistic=statistic, mode=mode, n_col_blocks=int(blocks),
                                 mask_sources=tuple(labels), wav_guard=guard)
        except hcss.SkyPoolTooSmall as e:
            raise ToolError(str(e))
        corrected = hcss.apply_sky(base, res)
        sigma = hcss.propagate_sky_variance(base_sig, res, np.shape(base))
        info = {'selfsky_applied': True, 'selfsky_statistic': res.statistic, 'selfsky_mode': res.mode,
                'selfsky_n_mask': res.n_mask, 'selfsky_sources': ' AND '.join(res.mask_sources),
                'selfsky_fallback_cols': len(res.fallback_cols)}
        g.apply_selfsky(corrected, sigma, res, m, info)
        viewer.fits_data = corrected
        viewer.clear_mask_preview()
        viewer.redraw_current_image()
        fpw._selfsky_sync_title()
        try:
            cs = viewer.current_spaxel
            if cs is not None:
                _show_spaxel(viewer, int(cs[0]), int(cs[1]))
        except Exception:
            pass
        return (f'Self-sky applied. {res.describe()}'
                + (f' {len(res.fallback_cols)} column block(s) fell back to the global sky.'
                   if res.fallback_cols else '') + ' Existing fits were made on the uncorrected cube: refit.')
    T(Tool('self_sky', 'Self-Sky: build a sky spectrum from object-free spaxels and subtract it '
           '(for ADDITIVE sky residuals the reduction left, e.g. a sky line fitted in every spaxel). '
           'vetoes (ANDed — a sky spaxel must pass all): {"source": "white_light", "percent": 60} '
           '(faintest 60%), {"source": "white_light", "op": "<", "threshold": v}, {"source": '
           '"channel_map", "wave_min", "wave_max", "sidebands", "op": "<", "threshold"} (line-free '
           '— use the galaxy\'s lines, never the artifact\'s own window), {"source": "map", "map", '
           '"op", "threshold"}. artifact=[lo, hi] arms the circularity guard. preview=true shows '
           'the pool only. Applying asks the user; revert=true restores the cube exactly. Never '
           'writes the FITS file.',
           self_sky, {'type': 'object', 'properties': {
               'vetoes': {'type': 'array', 'items': _CRIT_SCHEMA},
               'statistic': {'type': 'string', 'enum': ['median', 'p40', 'p25']},
               'mode': {'type': 'string', 'enum': ['global', 'per-column']},
               'blocks': {'type': 'integer'},
               'artifact': {'type': 'array', 'items': {'type': 'number'}},
               'preview': {'type': 'boolean'}, 'revert': {'type': 'boolean'}}},
           readonly=False, visible=True, title='Self-sky', timeout=600))

    # stellar continuum (pPXF) -----------------------------------------------------------------
    def add_stellar_continuum(library=None, wave_min=None, wave_max=None, moments=2, degree=-1,
                              mdegree=10, sigma_guess=150.0, mask_lines=True):
        _guard(viewer, model_edit=True)
        g, _d = _cube(viewer)
        hcppxf = getattr(g, 'hcppxf', None)          # None when pPXF failed to import
        if hcppxf is None:
            raise ToolError('pPXF is not installed in this HyperCube environment (pip install ppxf).')
        if str(getattr(g, 'WAVE_UNIT', 'Angstrom')).lower() not in ('angstrom', 'a', 'å', 'aa'):
            raise ToolError('Stellar templates are optical (Å); this cube is in '
                            f'{g.WAVE_UNIT}. Use a linear/polynomial continuum instead.')
        libs = hcppxf.list_libraries()
        if not libs:
            raise ToolError('No stellar template libraries are installed.')
        lib = library or next(iter(libs))
        if lib not in libs:
            raise ToolError(f'Unknown library {lib!r}. Available: ' + '; '.join(
                f'{k} ({v["label"]}, {v.get("lam_min", 0):.0f}–{v.get("lam_max", 0):.0f} Å rest)'
                for k, v in libs.items()))
        w = np.asarray(g.wavelengths, float)
        lo = float(np.nanmin(w) if wave_min is None else wave_min)
        hi = float(np.nanmax(w) if wave_max is None else wave_max)
        _x, _y = _here(viewer)
        fpw = _fpw(viewer)
        n0 = len(g.df_cont)
        fpw._fit_stellar_for_spaxel(dict(library=lib, fit_range=(min(lo, hi), max(lo, hi)),
                                         moments=4 if int(moments) == 4 else 2, degree=int(degree),
                                         mdegree=int(mdegree), sigma_guess=float(sigma_guess),
                                         mask_lines=bool(mask_lines)))
        if len(g.df_cont) <= n0:
            raise ToolError('pPXF did not produce a stellar region (see the console).')
        r = g.df_cont.iloc[-1]
        return [text(f'Stellar continuum ({lib}) fitted at spaxel ({_x}, {_y}) over {lo:.1f}–{hi:.1f} Å: '
                     f'V = {r["stellar_V_fit"]:.1f} km/s, σ* = {r["stellar_sigma_fit"]:.1f} km/s, '
                     f'χ²/dof = {r["stellar_chi2"]:.2f}. It is region {int(r["region_ID"]) + 1}; lines added '
                     'in its range sit on the stellar model. fit_stellar_cube fits it in every spaxel.')] \
            + get_screenshot_inner(viewer, 'spectrum')
    T(Tool('add_stellar_continuum', 'Fit a pPXF stellar continuum at the current spaxel and add it as '
           'a stellar region (Model → Fit Stellar Continuum). Optical (Å) cubes only. library: e.g. '
           'the eMILES / Indo-US sets (an unknown name lists them). wave_min/max: observed range '
           '(default: the whole cube). moments 2 (V, σ) or 4 (+h3, h4); mdegree = multiplicative '
           'polynomial; mask_lines masks the model\'s emission lines.',
           add_stellar_continuum, {'type': 'object', 'properties': {
               'library': {'type': 'string'}, 'wave_min': {'type': 'number'}, 'wave_max': {'type': 'number'},
               'moments': {'type': 'integer', 'enum': [2, 4]}, 'degree': {'type': 'integer'},
               'mdegree': {'type': 'integer'}, 'sigma_guess': {'type': 'number'},
               'mask_lines': {'type': 'boolean'}}},
           readonly=False, visible=True, title='Add stellar continuum', timeout=600))

    def fit_stellar_cube():
        _guard(viewer)
        g, d = _cube(viewer)
        if not (g.df_cont.get('cont_type', pd.Series(dtype=str)) == 'stellar').any():
            raise ToolError('There is no stellar region; call add_stellar_continuum first.')
        fpw = _fpw(viewer)
        gate = fpw.fit_gate()
        n = int(np.count_nonzero(gate)) if gate is not None else int(d.shape[1] * d.shape[2])
        if not _ask(viewer, 'Stellar Cube Fit', f'Run pPXF on {n} spaxels? This can take many minutes '
                    '(stellar kinematics only; nothing is written to disk).'):
            raise ToolError('The user declined the stellar cube fit.')
        jid = f'job{len(_JOBS) + 1}'
        job = _JOBS[jid] = {'kind': 'fit_stellar_cube', 'state': 'running',
                            'started': __import__('time').time(), 'ended': None, 'error': None,
                            'spaxels_planned': n}
        from PyQt5.QtCore import QTimer

        def run():
            import time as _t
            try:
                fpw._fit_stellar_cube_impl()
                job['state'] = 'done'
            except Exception as e:
                job['state'], job['error'] = 'error', f'{type(e).__name__}: {e}'
            job['ended'] = _t.time()
        QTimer.singleShot(0, run)
        return f'Started stellar cube fit {jid} on {n} spaxels. Poll get_job("{jid}").'
    T(Tool('fit_stellar_cube', 'Run pPXF in every gated spaxel (stellar V, σ maps; Fit Stellar '
           '(Cube)). Asks the user; runs as a job. Do it before fit_cube so the line fits sit on '
           'each spaxel\'s own stellar continuum.', fit_stellar_cube, readonly=False, visible=True,
           title='Fit stellar cube', timeout=900))

    # catalog layers ----------------------------------------------------------------------------
    def _catalog(name):
        import HyperCube_SkyCatalogs as hccat
        key = re.sub(r'[^a-z0-9]', '', str(name).lower())
        for c in hccat.PRESETS:
            if key in (re.sub(r'[^a-z0-9]', '', c.id.lower()), re.sub(r'[^a-z0-9]', '', c.title.lower())):
                return c
        hits = [c for c in hccat.PRESETS if key and key in re.sub(r'[^a-z0-9]', '', c.title.lower())]
        if len(hits) == 1:
            return hits[0]
        if '/' in str(name):                             # a VizieR table, e.g. VII/292/catalog
            return hccat.Catalog(str(name), str(name), providers=hccat._viz(str(name)))
        raise ToolError(f'Unknown catalog {name!r}. Presets: '
                        + ', '.join(f'{c.title} ({c.id})' for c in hccat.PRESETS)
                        + '; or a VizieR table ID such as "J/ApJS/199/26/table3".')

    def add_catalog_layer(catalog, wide=False, max_listed=50):
        import threading
        c = _catalog(catalog)
        box, done = {}, threading.Event()
        import HyperCube_SkyCatalogs as hccat

        def start():
            _guard(viewer)
            _cube(viewer)
            viewer._sky_add_async(c.title, lambda h, nx, ny: hccat.catalog_layer(c, h, nx, ny, bool(wide)),
                                  lambda lay: (box.setdefault('layer', lay), done.set()),
                                  lambda msg: (box.setdefault('error', msg), done.set()))
        server.call_on_gui(start, 30) if server.call_on_gui else start()
        if not done.wait(180):
            raise ToolError(f'{c.title}: no answer within 3 minutes; check list_sky_layers before retrying.')
        if 'error' in box:
            msg = box['error']
            if 'NoSources' in msg:
                return f'{c.title}: no sources in {"the wide field" if wide else "the cube field of view"}.'
            raise ToolError(f'{c.title}: {msg}')
        lay = box['layer']
        return [text(f'{c.title}: {len(lay)} source(s) drawn on the cube ({lay.source.get("via", "")}).'),
                json_text(_catalog_rows(lay, max_listed, _cube(viewer)[1].shape[-2:]))]
    T(Tool('add_catalog_layer', 'Query a catalog for sources in the cube\'s field and draw them as '
           'markers (Sky Layers → catalog). catalog: a preset (SIMBAD, NED, Gaia DR3, Pan-STARRS DR2, '
           'SDSS DR16, 2MASS, AllWISE, …) or a VizieR table ID. wide=true searches 3× the field. '
           'Returns the sources with their cube pixel positions.',
           add_catalog_layer, {'type': 'object', 'properties': {
               'catalog': {'type': 'string'}, 'wide': {'type': 'boolean'},
               'max_listed': {'type': 'integer'}}, 'required': ['catalog']},
           readonly=False, visible=True, title='Add catalog layer', timeout=200, on_gui=False))

    def get_catalog_sources(layer, max_rows=200):
        lay = _sky_find(viewer, layer)
        if lay.kind != 'catalog':
            raise ToolError(f'{lay.name} is not a catalog layer.')
        return json_text(_catalog_rows(lay, max_rows, _cube(viewer)[1].shape[-2:]))
    T(Tool('get_catalog_sources', 'The sources of a catalog layer: name, RA/Dec, cube x/y, and the '
           'catalog\'s main columns (type, redshift, magnitudes).', get_catalog_sources,
           {'type': 'object', 'properties': {'layer': {'type': 'string'},
                                             'max_rows': {'type': 'integer'}}, 'required': ['layer']},
           title='Get catalog sources'))


def _catalog_rows(lay, n, shape=None):
    ny, nx = shape if shape is not None else (np.inf, np.inf)
    rows = []
    for i in range(min(len(lay), int(n))):
        def dp(val, n):                        # decimal places, not significant figures
            val = float(val)
            return round(val, n) if np.isfinite(val) else None
        r = {'name': lay.label(i), 'ra_deg': dp(lay.ra[i], 6), 'dec_deg': dp(lay.dec[i], 6),
             'x': dp(lay.x[i], 2), 'y': dp(lay.y[i], 2),
             'in_cube': bool(-0.5 <= float(lay.x[i]) < nx - 0.5 and -0.5 <= float(lay.y[i]) < ny - 0.5)}
        for c in lay.info:
            v = lay.table[c].iloc[i]
            if not __import__('HyperCube_Sky').blank(v):
                r[c] = v.item() if hasattr(v, 'item') else v
        rows.append(r)
    return {'layer': lay.name, 'n_sources': len(lay), 'listed': len(rows), 'sources': rows}


def register_actions(server: hca.McpServer, viewer):
    T = server.add_tool

    # select_spaxel ------------------------------------------------------------
    def select_spaxel(x, y, lock=True):
        _guard(viewer)
        x, y = _select(viewer, x, y, lock)
        return f'Showing spaxel ({x}, {y})' + (' — locked, so the mouse will not move it.' if lock else '.')
    T(Tool('select_spaxel', 'Show a spaxel in the spectrum panel and (by default) lock the '
           'selection, as a click + L does. Model edits and single-spaxel fits act on it.',
           select_spaxel,
           {'type': 'object', 'properties': {'x': {'type': 'integer'}, 'y': {'type': 'integer'},
                                             'lock': {'type': 'boolean'}}, 'required': ['x', 'y']},
           readonly=False, visible=True, title='Select spaxel'))

    # set_source ------------------------------------------------------------------
    def set_source(name=None, redshift=None, resolve_with_ned=False):
        def gui_read():
            g = _G(viewer)
            return str(g.df_obs.loc[0, 'sourcename']) if len(g.df_obs) else ''
        cur_name = server.call_on_gui(gui_read, 10) if server.call_on_gui else gui_read()
        label = (name or '').strip() or cur_name
        note = ''
        if resolve_with_ned:
            if not label:
                raise ToolError('Give a name to resolve (or the user can resolve by coordinates in '
                                'the Source dialog).')
            import HyperCube_Coords as hcoord
            ned_name, z = hcoord.ned_object_redshift(label)      # network: off the GUI thread
            if z is None:
                raise ToolError(f'NED has no redshift for {label!r}' +
                                (f' (matched {ned_name})' if ned_name else ''))
            redshift = float(z)
            note = f' (NED matched {ned_name}; the user\'s name is kept)'

        def gui_write():
            _guard(viewer)
            g = _G(viewer)
            if len(g.df_obs) == 0:
                raise ToolError('nothing loaded')
            if name is not None:
                g.df_obs.loc[0, 'sourcename'] = label
            if redshift is not None:
                if not (float(redshift) > -1):
                    raise ToolError('redshift must be > -1')
                g.df_obs.loc[0, 'redshift'] = float(redshift)
            if viewer.fit_params_window is not None:
                viewer.fit_params_window.sync_obs_buttons()
            return {'name': str(g.df_obs.loc[0, 'sourcename']), 'redshift': _z(g)}
        st = server.call_on_gui(gui_write, 20) if server.call_on_gui else gui_write()
        return f'Source set: {st["name"] or "(no name)"}, z = {st["redshift"]}{note}.'
    T(Tool('set_source', 'Set the target name and/or redshift, or look the redshift up in NED by '
           'name. The user\'s name is authoritative: NED supplies z, never the label.',
           set_source,
           {'type': 'object', 'properties': {'name': {'type': 'string'},
                                             'redshift': {'type': 'number'},
                                             'resolve_with_ned': {'type': 'boolean'}}},
           readonly=False, visible=True, on_gui=False, timeout=40, title='Set source'))

    # add_continuum_region ---------------------------------------------------------
    def add_continuum_region(x1, x2):
        import HyperCube_Templates as hct
        _guard(viewer, model_edit=True)
        g, d = _cube(viewer)
        w = _wave(g, d)
        x1, x2 = sorted((float(x1), float(x2)))
        if x2 <= w.min() or x1 >= w.max() or (np.count_nonzero((w >= x1) & (w <= x2)) < 5):
            raise ToolError(f'{x1:g}–{x2:g} has fewer than 5 channels inside the cube '
                            f'({w[0]:.6g}–{w[-1]:.6g} {g.wave_label()})')
        for _, r in g.df_cont.iterrows():
            if x1 < float(r['x2']) and float(r['x1']) < x2:
                raise ToolError(f'overlaps region {int(r["region_ID"]) + 1} '
                                f'({float(r["x1"]):.6g}–{float(r["x2"]):.6g})')
        x, y = _here(viewer)
        slope, icpt = hct.seed_linear_continuum(np.asarray(d[:, y, x], float), w, x1, x2)
        rid = int(np.max(np.int64(g.df_cont['region_ID']))) + 1 if len(g.df_cont) else 0
        row = {'Continuum Name': 'Continuum', 'x1': x1, 'x2': x2,
               'Slope_0': float(slope), 'Intercept_0': float(icpt),
               'Slope_fit': np.nan, 'Intercept_fit': np.nan, 'region_ID': rid,
               'lineactor': None, 'cont_type': 'linear',
               'knots_x': [], 'knots_y_0': [], 'knots_y_fit': [],
               'poly_degree': np.nan, 'poly_coef_0': [], 'poly_coef_fit': [],
               'stellar_library': '', 'stellar_moments': 2}
        _everywhere(g, _append(row), 'df_cont')
        _redraw_model(viewer)
        return [text(f'Added region {rid + 1}: {x1:.6g}–{x2:.6g} {g.wave_label()}, linear continuum '
                     f'seeded from spaxel ({x}, {y}).'), json_text(_model_summary(g))]
    T(Tool('add_continuum_region', 'Add a spectral (fit) region x1–x2 in the cube\'s wavelength unit '
           'with a linear continuum seeded from the current spaxel. Lines are fitted only inside '
           'regions; give each line complex its own region with line-free continuum on both sides.',
           add_continuum_region,
           {'type': 'object', 'properties': {'x1': {'type': 'number'}, 'x2': {'type': 'number'}},
            'required': ['x1', 'x2']},
           readonly=False, visible=True, title='Add continuum region'))

    # add_line ----------------------------------------------------------------------
    def add_line(rest, name=None, velocity_kms=0.0, sigma_kms=None, amp=None, components=1,
                 vel_window_kms=None):
        _guard(viewer, model_edit=True)
        g, d = _cube(viewer)
        z = _z(g)
        if z is None:
            raise ToolError('Set the redshift first (set_source).')
        rest = float(rest)
        lam = rest * (1 + z) * (1 + float(velocity_kms) / hca_C)
        rid = _region_at(g, lam)
        if rid is None:
            raise ToolError(f'observed wavelength {lam:.6g} is not inside any continuum region; '
                            'add one around it first (add_continuum_region).')
        if not 1 <= int(components) <= 3:
            raise ToolError('components must be 1–3')
        if sigma_kms is None:
            R = _f(g.df_obs.loc[0, 'resolvingpower'])
            sigma_kms = max(60.0, (hca_C / R / 2.3548) * 1.3) if R else 100.0
        x, y = _here(viewer)
        w = _wave(g, d)
        sig = _kms_to_wl(sigma_kms, lam)
        win = (w > lam - 2 * sig) & (w < lam + 2 * sig)
        if amp is None:
            f = np.asarray(d[:, y, x], float)
            peak = np.nanmax(f[win]) if win.any() else np.nan
            amp = float(peak - _baseline_at(g, rid, lam)) if np.isfinite(peak) else 0.0
            amp = max(amp, 1e-6 * max(1.0, abs(_baseline_at(g, rid, lam))))
        base = name
        if not base:
            ion, lib_rest = g._identify_line(rest * (1 + z), z)
            base = g.line_name_for(ion, lib_rest) if ion and abs(lib_rest - rest) < 1e-3 * rest \
                else f'line_{rest:.6g}'
        existing = set(map(str, g.df['Line_Name'])) if len(g.df) else set()
        made = []
        for k in range(int(components)):
            nm = base if k == 0 else f'{base}_{"bcd"[k - 1]}'
            while nm in existing:
                nm = nm + '_x'
            existing.add(nm)
            s_k = sigma_kms * (1 if k == 0 else 3.0 * k)
            a_k = amp * (1 if k == 0 else 0.3 / k)
            lam_sys = rest * (1 + z)
            lo = lam_sys * (1 - vel_window_kms / hca_C) if vel_window_kms else -np.inf
            hi = lam_sys * (1 + vel_window_kms / hca_C) if vel_window_kms else np.inf
            lid = int(np.max(np.int64(g.df['Line_ID']))) + 1 if len(g.df) else 0
            row = {'Line_ID': lid, 'Line_Name': nm, 'SNR': np.nan, 'Rest Wavelength': rest,
                   'Amp_0': float(a_k), 'Amp_0_lowlim': 0.0, 'Amp_0_highlim': np.inf,
                   'Centroid_0': float(lam), 'Centroid_0_lowlim': lo, 'Centroid_0_highlim': hi,
                   'Sigma_0': _kms_to_wl(s_k, lam), 'Sigma_0_lowlim': 0.0, 'Sigma_0_highlim': np.inf,
                   'kgroup': '', 'kgroup_ref': False,
                   'Amp_fit': np.nan, 'Centroid_fit': np.nan, 'Sigma_fit': np.nan,
                   'region_ID': rid, 'curveactor': None, 'constraints': ['', '', '', '', '']}
            _everywhere(g, _append(row), 'df')
            made.append(f'{nm} (σ {s_k:.0f} km/s, amp {a_k:.4g})')
        _redraw_model(viewer)
        return [text(f'Added to region {rid + 1} at {lam:.6g} {g.wave_label()}: ' + '; '.join(made)
                     + f'. Amplitude measured above the continuum at spaxel ({x}, {y}).'),
                json_text(_model_summary(g))]
    T(Tool('add_line', 'Add a Gaussian emission line by REST wavelength (cube unit) at the current '
           'redshift, optionally offset by velocity_kms. components=2 or 3 adds broader, fainter '
           'components at the same position (named _b, _c) for outflows/wings. Initial amplitude '
           'is measured from the current spaxel; σ defaults to ~1.3× the instrumental width. '
           'Bounds default to the GUI\'s (amp ≥ 0, σ ≥ 0, centroid free) unless vel_window_kms '
           'is given; Smart Constraints sets physical bounds and ties.',
           add_line,
           {'type': 'object', 'properties': {
               'rest': {'type': 'number'}, 'name': {'type': 'string'},
               'velocity_kms': {'type': 'number'}, 'sigma_kms': {'type': 'number'},
               'amp': {'type': 'number'}, 'components': {'type': 'integer'},
               'vel_window_kms': {'type': 'number'}}, 'required': ['rest']},
           readonly=False, visible=True, title='Add line'))

    # remove_line / remove_region / clear_model --------------------------------------
    def remove_line(name):
        _guard(viewer, model_edit=True)
        g = _G(viewer)
        hit = g.df[g.df['Line_Name'].astype(str) == name] if len(g.df) else g.df
        if not len(hit):
            raise ToolError(f'no line named {name!r}; lines: {", ".join(map(str, g.df["Line_Name"])) or "none"}')
        r = hit.iloc[0]
        _fpw(viewer).on_deleteline_button_click(int(r['region_ID']), int(r['Line_ID']))
        _redraw_model(viewer)
        return [text(f'Removed {name}.'), json_text(_model_summary(g))]
    T(Tool('remove_line', 'Remove a line (by name) from the model, everywhere it is defined.',
           remove_line, {'type': 'object', 'properties': {'name': {'type': 'string'}},
                         'required': ['name']},
           readonly=False, visible=True, title='Remove line'))

    def remove_region(region):
        _guard(viewer, model_edit=True)
        g = _G(viewer)
        rid = int(region) - 1
        if not len(g.df_cont) or rid not in set(np.int64(g.df_cont['region_ID'])):
            raise ToolError(f'no region {region}; regions are numbered from 1 as in get_state')
        _fpw(viewer).on_deleteregion_button_click(rid)
        if len(g.df_cont):
            _redraw_model(viewer)
        return [text(f'Removed region {region} and its lines.'), json_text(_model_summary(g))]
    T(Tool('remove_region', 'Remove a continuum region (numbered from 1, as in get_state) and its '
           'lines.', remove_region,
           {'type': 'object', 'properties': {'region': {'type': 'integer'}}, 'required': ['region']},
           readonly=False, visible=True, title='Remove region'))

    # smart_constraints ----------------------------------------------------------------
    def smart_constraints(scenario='quiescent', apply=True, density_mode=None, balmer_mode=None):
        import HyperCube_SmartConstraints as hcsc
        _guard(viewer, model_edit=True)
        g = _G(viewer)
        if not len(g.df):
            raise ToolError('The model has no lines yet.')
        presets = {
            'quiescent': dict(assign_kgroups=True, split_ionization=False, add_relational_bounds=True,
                              set_absolute_bounds=True, density_mode='fix', balmer_mode='float',
                              wing_sides='free', lone_wing_side='free', limit_velocity_offset=False),
            'outflow': dict(assign_kgroups=True, split_ionization=True, add_relational_bounds=True,
                            set_absolute_bounds=True, density_mode='float', balmer_mode='float',
                            wing_sides='split', lone_wing_side='blue', limit_velocity_offset=True),
            'shock': dict(assign_kgroups=True, split_ionization=True, add_relational_bounds=True,
                          set_absolute_bounds=True, density_mode='float', balmer_mode='float',
                          wing_sides='split', lone_wing_side='free', limit_velocity_offset=True)}
        opts = dict(presets[scenario])          # the dialog's own defaults per scenario
        if density_mode:
            opts['density_mode'] = density_mode
        if balmer_mode:
            opts['balmer_mode'] = balmer_mode
        plan = hcsc.build_plan(
            g.df, scenario, tier_bounds=hcsc.default_tier_bounds(scenario, hcsc.tiers_present(g.df) or [1]),
            redshift=_z(g) if _z(g) is not None else np.nan, ip_threshold=hcsc.DEFAULT_IP_THRESHOLD_EV,
            line_library=g._line_library_in_wave_unit() if opts['split_ionization'] else None, **opts)
        summary = '\n'.join(plan.summary_lines)
        if not apply:
            return f'Preview ({scenario}; nothing changed):\n{summary}'
        _fpw(viewer)._apply_smart_constraint_plan(plan)
        _redraw_model(viewer)
        return [text(f'Applied Smart Constraints ({scenario}):\n{summary}'), json_text(_model_summary(g))]
    T(Tool('smart_constraints', 'Fill in physically standard ties and bounds with HyperCube\'s Smart '
           'Constraints, using the same defaults as its dialog: K-groups, doublet ratios '
           '([O III], [N II] fixed; [S II]/[O II] density doublets), relational bounds for broad '
           'components, absolute σ/centroid bounds. Scenarios: quiescent (one component), '
           'outflow (core + blueshifted broad), shock. apply=false previews.',
           smart_constraints,
           {'type': 'object', 'properties': {
               'scenario': {'type': 'string', 'enum': ['quiescent', 'outflow', 'shock']},
               'apply': {'type': 'boolean'},
               'density_mode': {'type': 'string', 'enum': ['fix', 'float']},
               'balmer_mode': {'type': 'string', 'enum': ['fix', 'float']}}},
           readonly=False, visible=True, title='Smart Constraints'))

    # fit_spaxel ------------------------------------------------------------------------
    def fit_spaxel(x=None, y=None):
        _guard(viewer)
        g, d = _cube(viewer)
        if not len(g.df_cont) or not len(g.df):
            raise ToolError('The model needs at least one region with a line.')
        if x is not None and y is not None:
            _select(viewer, x, y)
        else:
            x, y = _here(viewer)
            if not viewer.locked:
                _select(viewer, x, y)
        fpw = _fpw(viewer)
        fpw._fit_single_spaxel_impl()        # the Fit button's own path, minus its error popup
        rows = _fit_rows(g, x, y)
        if rows is None or rows.empty:
            raise ToolError(f'The fit at ({x}, {y}) produced no result (see the terminal).')
        table = _export_pick(g, rows).to_csv(index=False)
        at_bounds = []
        for _, l in g.df.iterrows():
            for p in ('Sigma', 'Amp'):
                v, lo, hi = (l.get(f'{p}_fit'), l.get(f'{p}_0_lowlim'), l.get(f'{p}_0_highlim'))
                try:
                    v, lo, hi = float(v), float(lo), float(hi)
                except (TypeError, ValueError):
                    continue
                tol = 1e-3 * max(abs(v), 1e-12)
                if np.isfinite(v) and ((np.isfinite(lo) and abs(v - lo) <= tol) or
                                       (np.isfinite(hi) and abs(v - hi) <= tol)):
                    at_bounds.append(f'{l["Line_Name"]} {p.lower()}')
        out = [text(f'Fitted spaxel ({x}, {y}).' +
                    (f' At a bound (not a measurement): {", ".join(at_bounds)}.' if at_bounds else '')),
               text(table)]
        try:
            out += get_screenshot_inner(viewer, 'spectrum')
        except Exception:
            pass
        return out
    T(Tool('fit_spaxel', 'Fit the model to one spaxel (default: the current one) with the Fit '
           'button\'s own code. Returns the fitted lines (σ in km/s, rchisq_w), parameters stuck on '
           'a bound, and a picture of the spectrum panel with the fit drawn.',
           fit_spaxel,
           {'type': 'object', 'properties': {'x': {'type': 'integer'}, 'y': {'type': 'integer'}}},
           readonly=False, visible=True, timeout=180, title='Fit spaxel'))

    # fit_cube (job) -----------------------------------------------------------------------
    def fit_cube():
        _guard(viewer)
        g, d = _cube(viewer)
        if not len(g.df_cont) or not len(g.df):
            raise ToolError('The model needs at least one region with a line.')
        fpw = _fpw(viewer)
        try:
            n = int(np.count_nonzero(fpw.fit_gate()))
        except Exception:
            n = int(d.shape[1] * d.shape[2])
        nl = len(g.df)
        if not _ask(viewer, 'Fit Cube',
                    f'Fit the current model ({nl} line component{"s" if nl != 1 else ""} in '
                    f'{len(g.df_cont)} region{"s" if len(g.df_cont) != 1 else ""}) to {n} spaxels?\n\n'
                    'This can take several minutes and replaces any existing cube fit in memory '
                    '(nothing is written to disk).'):
            raise ToolError('The user declined the cube fit.')
        jid = f'job{len(_JOBS) + 1}'
        job = _JOBS[jid] = {'kind': 'fit_cube', 'state': 'running', 'started': __import__('time').time(),
                            'ended': None, 'error': None, 'spaxels_planned': n}
        from PyQt5.QtCore import QTimer

        def run():
            import time as _t
            try:
                fpw.fit_cube()
                job['state'] = 'done'
            except Exception as e:
                job['state'], job['error'] = 'error', f'{type(e).__name__}: {e}'
            job['ended'] = _t.time()
        QTimer.singleShot(0, run)
        return f'Started cube fit {jid} on {n} spaxels. Poll get_job("{jid}") for progress.'
    T(Tool('fit_cube', 'Fit the model to every gated spaxel (asks the user first; runs as a '
           'background job — poll get_job). While it runs, state-changing tools refuse.',
           fit_cube, readonly=False, visible=True, timeout=900, title='Fit cube'))

    def get_job(job_id=None):
        import time as _t
        if not _JOBS:
            return 'No jobs have been started.'
        jid = job_id or list(_JOBS)[-1]
        job = _JOBS.get(jid)
        if job is None:
            raise ToolError(f'no job {jid!r}; jobs: {", ".join(_JOBS)}')
        st = {'job': jid, 'kind': job['kind'], 'state': job['state'],
              'elapsed_s': round((job['ended'] or _t.time()) - job['started'], 1)}
        if job['state'] == 'running':
            pb = getattr(_fpw_or_none(viewer), 'fit_progress_bar', None)
            lbl = getattr(_fpw_or_none(viewer), 'fit_progress_label', None)
            if pb is not None and pb.maximum() > 0:
                st['progress'] = f'{pb.value()} / {pb.maximum()}'
            if lbl is not None and lbl.text():
                st['status'] = lbl.text()
        if job['error']:
            st['error'] = job['error']
        if job['state'] == 'done':
            df = _fit_frame(_G(viewer))
            if df is not None:
                st['fit_rows'] = int(len(df))
                st['fitted_spaxels'] = int(len(df[['spaxel_x', 'spaxel_y']].drop_duplicates()))
                if 'rchisq_w' in df.columns:
                    r = pd.to_numeric(df['rchisq_w'], errors='coerce')
                    st['rchisq_w_median'] = _f(r.median())
                    st['rchisq_w_gt3_frac'] = _f((r > 3).mean(), 3)
        return st
    T(Tool('get_job', 'Status of a background job (default: the latest): running with progress, '
           'done (with a fit summary), or error.', get_job,
           {'type': 'object', 'properties': {'job_id': {'type': 'string'}}},
           title='Get job'))

    # saving -----------------------------------------------------------------------------
    def _target(path, suffix):
        base = Path(getattr(viewer, 'fits_path', '') or 'hypercube')
        p = Path(path).expanduser() if path else base.with_name(base.stem + suffix)
        if not p.is_absolute():
            p = base.parent / p
        return p

    def save_fit(path=None):
        _guard(viewer)
        g = _G(viewer)
        if _fit_frame(g) is None:
            raise ToolError('There is no fit to save.')
        p = _target(path, '_agent_Fit.csv')
        if p.suffix.lower() != '.csv':
            p = p.with_suffix('.csv')
        if not _ask(viewer, 'Save fit', f'Write the fit CSV to\n{p}' +
                    ('\n\nThis file EXISTS and will be overwritten.' if p.exists() else '') + '?'):
            raise ToolError('The user declined.')
        _fpw(viewer).write_cube_fit_csv(str(p))
        return f'Wrote {p}'
    T(Tool('save_fit', 'Write the fit table as HyperCube\'s fit CSV (asks the user; default '
           '<cube>_agent_Fit.csv beside the cube).', save_fit,
           {'type': 'object', 'properties': {'path': {'type': 'string'}}},
           readonly=False, title='Save fit CSV'))

    def save_session(path=None):
        _guard(viewer)
        p = _target(path, '_agent.hcsession')
        if p.suffix != '.hcsession':
            p = p.with_name(p.name + '.hcsession')
        if not _ask(viewer, 'Save session', f'Save the session to\n{p}' +
                    ('\n\nThis file EXISTS and will be overwritten.' if p.exists() else '') + '?'):
            raise ToolError('The user declined.')
        viewer.save_session_to(str(p))
        return f'Saved {p}'
    T(Tool('save_session', 'Save the whole HyperCube session (asks the user; default '
           '<cube>_agent.hcsession beside the cube).', save_session,
           {'type': 'object', 'properties': {'path': {'type': 'string'}}},
           readonly=False, title='Save session'))

    def undo():
        return undo_last(server, viewer, by='agent')
    T(Tool('undo', 'Undo the most recent model change or single-spaxel fit (yours or the '
           'user\'s Undo button share one history; cube fits and saves are not undoable).',
           undo, readonly=False, visible=True, title='Undo'))

    register_sky(server, viewer)
    register_refine(server, viewer)
    register_more(server, viewer)

    for name in UNDOABLE:
        t = server.tools[name]
        t.handler = _undoable(server, viewer, name, t.handler, t.on_gui)

    def get_journal():
        return server.journal or 'No state-changing calls yet.'
    T(Tool('get_journal', 'Every state-changing call made in this session, in order.',
           get_journal, title='Journal'))
    server.add_resource(Resource('hypercube://journal', 'Agent journal',
                                 'Every state-changing call in this session.',
                                 lambda: __import__('json').dumps(server.journal, indent=1,
                                                                  default=hca._json_default),
                                 mime_type='application/json'))


def _fpw_or_none(viewer):
    return getattr(viewer, 'fit_params_window', None)


def get_screenshot_inner(viewer, panel):
    from PyQt5.QtCore import QBuffer, QIODevice, Qt
    widget = {'window': viewer, 'cube': getattr(viewer, 'canvas', None),
              'spectrum': getattr(viewer, 'spectrum_canvas', None),
              'workbench': getattr(viewer, 'workbench', None)}.get(panel)
    if widget is None:
        raise ToolError(f'panel {panel!r} is not available right now')
    try:
        widget.draw()                       # matplotlib canvases: flush a pending draw_idle
    except Exception:
        pass
    pm = widget.grab()
    if pm.width() > 1600:
        pm = pm.scaledToWidth(1600, Qt.SmoothTransformation)
    buf = QBuffer()
    buf.open(QIODevice.WriteOnly)
    pm.save(buf, 'PNG')
    return [text(f'Screenshot of the {panel} ({pm.width()}×{pm.height()} px): what the user sees.'),
            image_png(bytes(buf.data()))]
