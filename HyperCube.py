#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar 28 15:01:22 2025

@author: justin
"""

# Real module attribute (it used to sit inside the docstring, where nothing could
# read it and it went stale). Keep in step with CHANGELOG.md and the git tag.
__version__ = "0.7.0"



import sys
import numpy as np
import pandas as pd
import ast  # For safely evaluating strings as Python literals
import re
from functools import partial
import csv
import gc
import pickle
import time
import psutil
import os
from multiprocessing import shared_memory
from pathlib import Path
import warnings

from matplotlib import pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.patches as patches
from matplotlib.lines import Line2D

from astropy.io import fits
from astropy.wcs import WCS
from astropy.io.fits.verify import VerifyWarning

# ESO/MUSE headers carry thousands of long "HIERARCH ESO ..." keywords, and
# astropy emits one VerifyWarning per card every time such a header is copied
# or rebuilt.  The HIERARCH convention is exactly what we want here, so the
# warning carries no information -- and formatting tens of thousands of them
# through astropy's logger visibly stalls cube ingest.
warnings.filterwarnings('ignore', category=VerifyWarning)

from PyQt5 import QtWidgets, QtGui
from PyQt5.QtCore import Qt, QTimer, QSize, QSettings, QEventLoop, QEvent, QObject, QPoint, pyqtSignal, QThread

# QtWebEngine (the Support tab's terminal) must be imported, or OpenGL contexts
# shared, BEFORE the QApplication exists; importing it later raises. It costs
# ~0.05 s, and HyperCube runs fine without it (the Support tab then says so).
try:
    from PyQt5.QtCore import QCoreApplication as _QCA
    if _QCA.instance() is None:
        _QCA.setAttribute(Qt.AA_ShareOpenGLContexts)
    from PyQt5 import QtWebEngineWidgets as _QtWebEngineWidgets  # noqa: F401
except Exception:
    _QtWebEngineWidgets = None
from PyQt5.QtWidgets import (
    QVBoxLayout, QPushButton, QLineEdit, QScrollArea, QGridLayout,
    QWidget, QLabel, QFrame, QMenu, QTextEdit, QMainWindow,
    QHBoxLayout, QMenuBar, QProgressBar, QDialog, QSplashScreen,
    QAction, QSplitter, QFileDialog, QApplication, QGroupBox, QMessageBox,
    QDockWidget, QComboBox, QScrollBar, QCheckBox, QRadioButton, QButtonGroup,
    QInputDialog, QFormLayout)
from PyQt5.QtGui import QFontMetrics, QPixmap, QGuiApplication, QCursor
from PyQt5.QtGui import QKeySequence

from lmfit import Model, Parameters

import HyperCube_ModelFunctions
import HyperCube_fit  # Qt-free per-spaxel fit kernel (shared by serial + parallel)
import HyperCube_Noise  # Qt-free variance/error-cube discovery + empirical noise
import HyperCube_LSF    # Qt-free instrument line-spread functions
import HyperCube_Templates as hct  # Qt-free rest-frame model templates
import HyperCube_Coords as hcoord  # Qt-free target coordinates from headers + NED by position
import HyperCube_Agent as hcagent   # Qt-free MCP server for the Support Astronomer (stdlib only)
import HyperCube_Sky as hcsky  # Qt-free Sky Layers: layer stack, geometry, HiPS cutouts
import HyperCube_SkyArchives as hcarch  # Qt-free archive images + local FITS for Sky Layers
import HyperCube_SkyCatalogs as hccat  # Qt-free catalog sources (SIMBAD, NED, Gaia, VizieR…)
import HyperCube_Quality as hcq  # Qt-free fit-quality criteria (Rectify goodness)
import HyperCube_SmartConstraints as hcsc  # Qt-free auto-constraint/K-group logic
import HyperCube_SelfSky as hcss  # Qt-free self-sky subtraction (SPEC: HyperCube_SelfSky_SPEC.md)
import HyperCube_VelocitySeed as hcvs  # Qt-free per-spaxel velocity seeds for cube fits
import HyperCube_Workbench as hcwb  # Workbench: tabbed tool panel (SPEC: HyperCube_Workbench_SPEC.md)
try:
    import HyperCube_pPXF as hcppxf
except Exception as _e:
    hcppxf = None
    print(f"pPXF stellar fitting unavailable: {_e}")







# Global variables for application-wide FITS access
global FITS_HEADER, FITS_DATA
FITS_HEADER = None
FITS_DATA = None

# ── Self-sky subtraction ─────────────────────────────────────────────────────
# The correction is non-destructive: the pristine cube and error cube are kept
# here so Revert restores them exactly, and so a corrected cube can never be
# mistaken for an uncorrected one (SELFSKY_INFO is written into the fit CSV).
SELFSKY_ORIG_CUBE = None    # ndarray  — the cube as loaded, before subtraction
SELFSKY_ORIG_SIGMA = None   # ndarray  — ERROR_CUBE before the variance penalty
SELFSKY_RESULT = None       # hcss.SkyResult
SELFSKY_MASK = None         # bool (ny, nx) — stored so a session can rebuild
SELFSKY_INFO = {}           # provenance dict written to the fit CSV
# The loaded FILE already holds a subtraction (written by "Write to FITS"):
# the science header's HCSKY* record, else None. Distinct from an in-memory
# correction -- the data on disk are corrected, so nothing may subtract again.
SELFSKY_IN_FILE = None


def selfsky_active():
    return SELFSKY_RESULT is not None


def sync_selfsky_file_state(header):
    """Read the HCSKY* record from a freshly loaded science header."""
    global SELFSKY_IN_FILE
    try:
        flagged = header is not None and bool(header.get(hcss.SKY_FLAG, False))
    except Exception:
        flagged = False
    SELFSKY_IN_FILE = ({k: header.get(k) for k in hcss.SKY_KEYS if k in header}
                       if flagged else None)


def selfsky_provenance():
    """Provenance columns for the fit CSV's scale/units block.

    A silently sky-corrected cube must not be indistinguishable from an
    uncorrected one in the fit output (SPEC 2.7) -- including one whose
    correction was written into the FITS file itself.
    """
    if SELFSKY_IN_FILE is not None:
        return {'selfsky_applied': 'in FITS file',
                'selfsky_statistic': SELFSKY_IN_FILE.get('HCSKYSTA', ''),
                'selfsky_mode': SELFSKY_IN_FILE.get('HCSKYMOD', ''),
                'selfsky_n_mask': SELFSKY_IN_FILE.get('HCSKYNM', ''),
                'selfsky_written': SELFSKY_IN_FILE.get('HCSKYDAT', '')}
    if not selfsky_active():
        return {'selfsky_applied': False}
    return dict(SELFSKY_INFO)


def apply_selfsky(cube_corrected, sigma_corrected, result, mask, info):
    """Install a self-sky correction, remembering what to restore."""
    global FITS_DATA, ERROR_CUBE
    global SELFSKY_ORIG_CUBE, SELFSKY_ORIG_SIGMA, SELFSKY_RESULT, SELFSKY_MASK, SELFSKY_INFO
    if SELFSKY_ORIG_CUBE is None:          # first apply: remember the pristine state
        SELFSKY_ORIG_CUBE = FITS_DATA
        SELFSKY_ORIG_SIGMA = ERROR_CUBE
    FITS_DATA = cube_corrected
    if sigma_corrected is not None:
        ERROR_CUBE = sigma_corrected
    SELFSKY_RESULT, SELFSKY_MASK, SELFSKY_INFO = result, mask, dict(info)


def bake_selfsky_into_file_state(file_record):
    """After "Write to FITS": the loaded data now ARE the file's data, so drop the
    in-memory correction (there is nothing left to revert in memory -- Revert
    would restore the uncorrected cube while the file stays corrected) and
    record the correction as belonging to the file."""
    global SELFSKY_ORIG_CUBE, SELFSKY_ORIG_SIGMA, SELFSKY_RESULT, SELFSKY_MASK, SELFSKY_INFO
    global SELFSKY_IN_FILE
    SELFSKY_ORIG_CUBE = SELFSKY_ORIG_SIGMA = None
    SELFSKY_RESULT = SELFSKY_MASK = None
    SELFSKY_INFO = {}
    SELFSKY_IN_FILE = dict(file_record)


def revert_selfsky():
    """Restore the pristine cube and error cube. Returns True if anything changed."""
    global FITS_DATA, ERROR_CUBE
    global SELFSKY_ORIG_CUBE, SELFSKY_ORIG_SIGMA, SELFSKY_RESULT, SELFSKY_MASK, SELFSKY_INFO
    if SELFSKY_ORIG_CUBE is None:
        return False
    FITS_DATA = SELFSKY_ORIG_CUBE
    ERROR_CUBE = SELFSKY_ORIG_SIGMA
    SELFSKY_ORIG_CUBE = SELFSKY_ORIG_SIGMA = None
    SELFSKY_RESULT = SELFSKY_MASK = None
    SELFSKY_INFO = {}
    return True


# ── Measurement errors ───────────────────────────────────────────────────────
# ERROR_CUBE holds per-pixel 1σ flux uncertainties with the same shape as
# FITS_DATA (converted from whatever the file stores — variance, error or
# inverse variance), or None when no error cube is in use, in which case each
# spaxel's noise is measured empirically from its own line-free continuum.
# ERROR_INFO records where it came from, for the fit output and the dialog.
global ERROR_CUBE, ERROR_INFO
ERROR_CUBE = None
ERROR_INFO = {'source': HyperCube_Noise.SRC_EMPIRICAL, 'mode': 'empirical'}

global viewing_fit
viewing_fit = False

global spectral_count
spectral_count = None

global df_obs, df, df_cont, df_fit

global fit_results
fit_results = []
constraints = []

# ── Per-spaxel model overrides ───────────────────────────────────────────────
# base_df_cont / base_df hold the locked schema template that "Fit Cube" uses.
# spaxel_overrides maps (x, y) -> {'df_cont', 'df'} for spaxels the user has
# manually edited.  The override keeps the SAME schema as the base (same number
# of regions and lines, same region_IDs / Line_IDs / Line_Names) — only values
# (continuum type/shape, line initial guesses & bounds) differ.  This keeps line
# maps hole-free: every spaxel still fits the same set of lines.
global base_df_cont, base_df, spaxel_overrides
base_df_cont = None
base_df = None
spaxel_overrides = {}

# ── Stellar (pPXF) state ─────────────────────────────────────────────────────
# STELLAR_CACHE[(x,y)] holds the cached "optimal template" + grids returned by
# HyperCube_pPXF.fit_stellar, so a stellar region's baseline can be re-rendered
# instantly (on V/sigma/scale edits) and used as a fixed baseline under emission
# lines. _STELLAR_LIBS caches prepared TemplateLibrary objects by name.
global STELLAR_CACHE, _STELLAR_LIBS, df_stellar
STELLAR_CACHE = {}
# STELLAR_BASELINES[(x,y,rid)] = (first channel index, float32 baseline over the
# region): the stellar continuum a PARALLEL cube fit subtracted, kept so the
# fitted-model overlay draws without re-running pPXF on hover (~170 ms/spaxel).
# A full STELLAR_CACHE entry is ~62 kB/spaxel; this is ~6 kB. Saved in sessions.
# Anything that refits a spaxel's stellar continuum must drop its entry here.
STELLAR_BASELINES = {}
_STELLAR_LIBS = {}
# Per-spaxel stellar kinematics results (one row per spaxel) for maps/persistence.
df_stellar = pd.DataFrame({})

# Columns a stellar continuum region adds to df_cont (alongside the standard ones).
_STELLAR_COLS = {
    'stellar_library': '', 'stellar_V_0': np.nan, 'stellar_sigma_0': np.nan,
    'stellar_h3_0': np.nan, 'stellar_h4_0': np.nan, 'stellar_scale_0': np.nan,
    'stellar_V_fit': np.nan, 'stellar_sigma_fit': np.nan, 'stellar_h3_fit': np.nan,
    'stellar_h4_fit': np.nan, 'stellar_scale_fit': np.nan, 'stellar_moments': 2,
    'stellar_chi2': np.nan,
}

global spectrum

global snr_map
global snr_value
snr_value = 0

# Cached S/N map, keyed on everything it depends on EXCEPT the threshold
# (see FitParamsWindow._snr_map_cache_key). Computing it touches every
# spaxel of the cube, while the threshold only sets a contour level, so a
# threshold change must not pay for a recomputation.
_SNR_CACHE = {'key': None, 'map': None}

# Bumped whenever the S/N formula itself changes, so a map cached by an older
# definition cannot survive into a session running the new one. v2 subtracts
# the local continuum before dividing by the noise.
_SNR_FORMULA_VERSION = 2


def _flank_continuum(cont):
    """Continuum level and noise per spaxel, from the two flanks of a line.

    Returns `(level, noise)`, both (nx, ny). The flanks are not reliably
    line-free — at z≈0.04 both [N II] lines sit inside Hα's default flanks — so
    the level is taken after clipping emission away: two asymmetric passes drop
    channels more than 3σ *above* the running median, which removes line cores
    while leaving the noise distribution, and any absorption, untouched. A plain
    median would be biased upward by exactly the lines whose S/N we are trying
    to measure, and that bias is then subtracted straight off the line.
    """
    level = np.median(cont, axis=0)
    noise = 1.4826 * np.median(np.abs(cont - level), axis=0)
    for _ in range(2):
        scale = np.isfinite(noise) & (noise > 0) & np.isfinite(level)
        # Where there is no usable scale, clip nothing rather than everything.
        hi = np.where(scale, level + 3.0 * noise, np.inf)
        kept = np.where(cont <= hi, cont, np.nan)
        with warnings.catch_warnings():
            # A spaxel that is NaN throughout has no continuum to report; the
            # NaN it yields is the answer, and `usable` drops it downstream.
            warnings.simplefilter('ignore', RuntimeWarning)
            level = np.nanmedian(kept, axis=0)
            noise = 1.4826 * np.nanmedian(np.abs(kept - level), axis=0)
    return level, noise


def compute_snr_map(data, wavelengths, centroids, search_window_width,
                    continuum_offset, continuum_width, per_line=False):
    """Per spaxel, the best S/N over the given line centres.

    With per_line=True, returns the list of one map per usable centroid instead
    of their maximum, in the order the centroids were given. The per-line maps
    are what the combined map is built FROM, so the two can never disagree —
    which is the reason this is a flag here rather than a second function.

    S/N per line = (95th-percentile flux in a window around the line centre,
    **minus the local continuum**) / (MAD-based noise in the two continuum
    flanks). The subtraction is what makes this a line measurement rather than
    a brightness measurement: without it the ratio is (continuum + line)/noise,
    so a bright continuum source with no emission at all passes any threshold —
    a foreground star in UGC 05101 scored 43 on a spectrum with no Ha in it.

    Every mask depends only on `wavelengths` and the line centre — not on the
    spaxel — so each line is one pass of whole-array operations rather than
    nx*ny Python iterations.

    Free function so the GUI and the headless runner cannot drift apart on the
    definition of S/N, the way the parameter builders did.
    """
    wavelengths = np.asarray(wavelengths, dtype=float)
    _, nx, ny = np.shape(data)
    per_line_maps = []
    for line_center in centroids:
        try:
            line_center = float(line_center)
        except (TypeError, ValueError):
            continue
        if not np.isfinite(line_center):
            continue

        line_mask = ((wavelengths >= line_center - search_window_width / 2) &
                     (wavelengths <= line_center + search_window_width / 2))
        # Both flanks in one mask: the noise is a median, which does not care
        # about the order the two sides are concatenated in.
        cont_mask = (((wavelengths >= line_center - continuum_offset - continuum_width) &
                      (wavelengths <= line_center - continuum_offset)) |
                     ((wavelengths <= line_center + continuum_offset + continuum_width) &
                      (wavelengths >= line_center + continuum_offset)))

        peak_flux = (np.percentile(data[line_mask], 95, axis=0)
                     if line_mask.any() else np.zeros((nx, ny)))
        if cont_mask.sum() > 1:
            level, noise = _flank_continuum(
                np.asarray(data[cont_mask], dtype=np.float64))
        else:
            level = np.zeros((nx, ny))
            noise = np.full((nx, ny), np.nan)

        with np.errstate(divide='ignore', invalid='ignore'):
            usable = np.isfinite(noise) & (noise > 0) & np.isfinite(level)
            # The line above its own continuum — not the total flux there.
            amplitude = peak_flux - level
            per_line_maps.append(np.where(usable,
                                          amplitude / np.where(usable, noise, 1.0), 0.0))

    if per_line:
        return per_line_maps
    if not per_line_maps:
        return np.zeros((nx, ny))
    with warnings.catch_warnings():
        # A spaxel that is NaN in every line's window has no S/N to report;
        # nanmax says so with a warning and a NaN, which is the answer.
        warnings.simplefilter('ignore', RuntimeWarning)
        return np.nanmax(np.stack(per_line_maps, axis=0), axis=0)


def invalidate_snr_cache(reason=''):
    """Drop the cached S/N map. Call from anywhere the cube, its wavelength
    grid or its flux scale changes underneath the cache key."""
    global _SNR_CACHE
    if _SNR_CACHE.get('map') is not None and reason:
        print(f'S/N map cache cleared ({reason}).')
    _SNR_CACHE = {'key': None, 'map': None}


# Per-LINE S/N maps for the Mask Spaxels S/N tab. A line's map is computed the
# first time that line is ticked and then kept -- in memory for the session and
# in `<cube>.snr_cache.npz` beside the cube for later sessions -- so re-opening
# the dialog, or ticking lines in a different combination, never recomputes it.
# The key carries everything the map depends on, so it cannot go stale: the
# cube file (name, size, modification time -- a "Write to FITS" changes it), the
# flux scale, any in-memory self-sky correction, the line centre, the windows
# (which follow the wavelength sampling) and the S/N formula version.
_SNR_LINE_CACHE = {}
_SNR_LINE_DISK_LOADED = set()


def _snr_line_key(cube_path, centroid, windows, flux_scale):
    import hashlib
    parts = [f'v{_SNR_FORMULA_VERSION}', f'cen={float(centroid):.4f}',
             'win=' + ','.join(f'{w:.6f}' for w in windows),
             f'scale={flux_scale}', f'shape={tuple(np.shape(FITS_DATA))}']
    if cube_path and os.path.exists(cube_path):
        st = os.stat(cube_path)
        parts += [os.path.basename(cube_path), str(st.st_size), str(int(st.st_mtime))]
    else:
        parts.append(f'mem={id(FITS_DATA)}')         # no file: this array only
    if selfsky_active():
        sky = np.ascontiguousarray(np.asarray(SELFSKY_RESULT.sky, dtype=np.float64))
        parts.append('sky=' + hashlib.sha1(sky.tobytes()).hexdigest()[:16])
    return '|'.join(parts)


def _snr_disk_path(cube_path):
    return (os.path.splitext(cube_path)[0] + '.snr_cache.npz'
            if cube_path and os.path.exists(cube_path) else None)


def _snr_disk_name(key):
    import hashlib
    return 'k' + hashlib.sha1(key.encode()).hexdigest()[:24]


def snr_line_map(centroid, cube_path=None, flux_scale=1.0):
    """This line's per-spaxel S/N map (the shared `compute_snr_map` definition),
    computed at most once per cube state. Returns (map, was_cached)."""
    d_lam = float(np.median(np.diff(np.asarray(wavelengths, dtype=float))))
    windows = (50 * d_lam, 60 * d_lam, 70 * d_lam)
    key = _snr_line_key(cube_path, centroid, windows, flux_scale)
    if key in _SNR_LINE_CACHE:
        return _SNR_LINE_CACHE[key], True
    disk = _snr_disk_path(cube_path)
    name = _snr_disk_name(key)
    if disk and os.path.exists(disk):
        try:
            with np.load(disk) as z:
                if name in z.files:
                    _SNR_LINE_CACHE[key] = np.asarray(z[name], dtype=float)
                    return _SNR_LINE_CACHE[key], True
        except Exception as e:
            print(f'S/N cache {os.path.basename(disk)} unreadable ({e}); recomputing.')
    maps = compute_snr_map(FITS_DATA, wavelengths, [centroid], *windows, per_line=True)
    snr = np.asarray(maps[0], dtype=float) if maps else np.zeros(np.shape(FITS_DATA)[1:])
    _SNR_LINE_CACHE[key] = snr
    if disk:
        try:
            stored = {}
            if os.path.exists(disk):
                with np.load(disk) as z:
                    stored = {k: z[k] for k in z.files}
            stored[name] = snr.astype(np.float32)
            tmp = disk + '.tmp.npz'
            np.savez_compressed(tmp, **stored)
            os.replace(tmp, disk)
        except Exception as e:
            print(f'S/N cache could not be written beside the cube ({e}); kept in memory only.')
    return snr, False

data_observation_init = {'sourcename': [''],
                    'redshift': [''],
                    'resolvingpower': ['']}

# Where the current resolving power came from — shown in the R button's
# tooltip, so a value HyperCube derived is never mistaken for one the user
# entered. Empty when R was typed by hand or never established.
R_PROVENANCE = ''

# Set once we have warned that pPXF is guessing at R, so the warning appears
# once per cube rather than once per spaxel.
_R_FALLBACK_WARNED = False


def resolving_power_for_templates(default=3000.0):
    """R to convolve the stellar templates with, announcing any guess.

    R sets the instrumental width pPXF removes from sigma_*, so falling back to
    a default silently turns an unknown into an unmarked assumption.
    """
    global _R_FALLBACK_WARNED
    R = _safe_float(df_obs.loc[0, 'resolvingpower']) if len(df_obs) else np.nan
    if np.isfinite(R) and R > 0:
        return float(R)
    if not _R_FALLBACK_WARNED:
        _R_FALLBACK_WARNED = True
        print(f'pPXF: no resolving power set for this cube — assuming R = '
              f'{default:g} to convolve the templates. R sets the instrumental '
              f'width removed from sigma_*, so set it with the "R:" button if '
              f'{default:g} is wrong here.')
    return float(default)

df_obs = pd.DataFrame(data_observation_init)


# Sample data for continuum and lines.
# cont_type is 'linear' (Slope_0/Intercept_0 model) or 'spline' (knot-based).
# For spline rows the knots_* columns hold lists of floats and the Slope/
# Intercept columns are NaN; for linear rows the knots_* columns are empty.
# New columns are appended AFTER lineactor so region_ID stays at index 7.
data_cont_init = {'Continuum Name': [],
             'x1': [],
             'x2': [],
             'Slope_0': [],
             'Intercept_0': [],
             'Slope_fit': [],
             'Intercept_fit': [],
             'region_ID': [],
             'lineactor': [],
             'cont_type': [],
             'knots_x': [],
             'knots_y_0': [],
             'knots_y_fit': [],
             # Polynomial (Chebyshev) continuum: degree + coefficient lists
             # (coefficients are over the Chebyshev domain [x1, x2]).
             'poly_degree': [],
             'poly_coef_0': [],
             'poly_coef_fit': []}

df_cont = pd.DataFrame(data_cont_init)

data_lines_init = {'Line_ID': [],
        'Line_Name': [],
        'SNR': [],
        'Rest Wavelength':[],
        'Amp_0': [],
        'Amp_0_lowlim': [],
        'Amp_0_highlim': [],
        'Centroid_0': [],
        'Centroid_0_lowlim': [],
        'Centroid_0_highlim': [],
        'Sigma_0': [],
        'Sigma_0_lowlim': [],
        'Sigma_0_highlim': [],
        'Constraints': np.array(5),
        'kgroup': [],
        'kgroup_ref': [],
        'Amp_fit': [],
        'Centroid_fit': [],
        'Sigma_fit': [],
        'region_ID': [],
        'curveactor': []}

df = pd.DataFrame(data_lines_init)


df_fit = pd.DataFrame({})


def _ref_line_name(token):
    """Extract the referenced line name from a 'param_[line name]' token.

    Tolerates line names that themselves contain brackets or spaces, e.g.
    '[S II]_6716' in 'amp_[[S II]_6716]'. The greedy match captures up to the
    final ']', so forbidden-line names parse correctly.
    """
    m = re.search(r'_\[(.*)\]', token)
    return m.group(1).strip() if m else None


# Speed of light (km/s), used to present Gaussian sigma as a velocity dispersion.
C_KMS = 299792.458


# ── Display / UI scaling ─────────────────────────────────────────────────────
# The layout and the .qss theme were written against a 9 pt UI font on a 96 dpi
# display, with hardcoded pixel sizes (9 px button text, 24-32 px control
# heights). On a high-density or OS-scaled monitor that renders far too small.
# Sizes are therefore derived at run time from the platform's own UI font plus
# an optional user preference, and Qt's high-DPI scaling is switched on in
# main() so the whole UI follows the display's scale factor.
UI_DESIGN_PT = 9.0                 # UI font size the layout was designed against
UI_SCALE_MIN, UI_SCALE_MAX = 0.7, 3.0
UI_SCALE_STEP = 1.1                # View > UI Scale > Larger / Smaller

# Font roles, as multiples of the platform UI font size.
_UI_FONT_ROLES = {'small': 0.92, 'normal': 1.0, 'header': 1.45}

_UI_PLATFORM_PT = UI_DESIGN_PT     # the platform's own UI font size
_UI_SCALE_NOTICE_SHOWN = False     # the "restart to apply everywhere" note
_UI_USER_SCALE = 1.0               # the user's preference (persisted)
_UI_SCALE = 1.0                    # effective multiplier for pixel dimensions


def ui_scale():
    """Effective multiplier applied to hardcoded pixel dimensions."""
    return _UI_SCALE


def ui_px(n):
    """Scale a hardcoded pixel dimension to the current UI scale."""
    try:
        return max(1, int(round(float(n) * _UI_SCALE)))
    except (TypeError, ValueError):
        return n


def ui_font_factor():
    """Multiplier taking a design-time font size to the current UI scale."""
    return (_UI_PLATFORM_PT / UI_DESIGN_PT) * _UI_USER_SCALE


def ui_font_pt(role='normal'):
    """Point size for a font role, following the platform font + user scale."""
    return round(_UI_PLATFORM_PT * _UI_FONT_ROLES.get(role, 1.0) * _UI_USER_SCALE, 1)


def ui_font_css(role='normal'):
    """A `font-size` declaration for inline stylesheets, in **points** so it
    tracks the platform font and the display scale rather than raw pixels."""
    return f'font-size: {ui_font_pt(role)}pt;'


def ui_fs(points):
    """Scale a matplotlib font size (already in points) by the UI scale."""
    try:
        return max(4.0, round(float(points) * ui_font_factor(), 1))
    except (TypeError, ValueError):
        return points


def enable_high_dpi():
    """Opt in to Qt's high-DPI scaling. MUST run before a QApplication exists."""
    for attr in ('AA_EnableHighDpiScaling', 'AA_UseHighDpiPixmaps'):
        if hasattr(Qt, attr):
            QApplication.setAttribute(getattr(Qt, attr), True)
    # Without PassThrough, Qt rounds a fractional display scale (Windows 125% /
    # 150%) down to the nearest integer — which is exactly what renders a scaled
    # desktop at 100%, i.e. tiny.
    try:
        QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    except Exception:
        pass


def _apply_matplotlib_scale():
    """Keep the embedded matplotlib panels in step with the UI scale."""
    base = _UI_PLATFORM_PT * _UI_USER_SCALE
    try:
        plt.rcParams.update({
            'font.size': round(base * 0.85, 1),
            'axes.titlesize': round(base * 0.95, 1),
            'axes.labelsize': round(base * 0.90, 1),
            'xtick.labelsize': round(base * 0.80, 1),
            'ytick.labelsize': round(base * 0.80, 1),
            'legend.fontsize': round(base * 0.80, 1),
        })
    except Exception as e:
        print(f'UI scale: could not update matplotlib defaults: {e}')


def init_ui_scale(app):
    """Derive the UI scale from the platform font and the saved preference."""
    global _UI_PLATFORM_PT, _UI_USER_SCALE, _UI_SCALE
    pt = app.font().pointSizeF()
    _UI_PLATFORM_PT = pt if pt and pt > 0 else UI_DESIGN_PT
    try:
        _UI_USER_SCALE = float(QSettings('HyperCube', 'HyperCube').value('ui/scale', 1.0))
    except (TypeError, ValueError):
        _UI_USER_SCALE = 1.0
    _UI_USER_SCALE = min(max(_UI_USER_SCALE, UI_SCALE_MIN), UI_SCALE_MAX)
    # Pixel dimensions only ever grow: a platform whose UI font is larger than
    # the design's needs proportionally taller controls, but a smaller one must
    # not shrink them below what the layout already assumed.
    grow = min(max(_UI_PLATFORM_PT / UI_DESIGN_PT, 1.0), 1.5)
    _UI_SCALE = grow * _UI_USER_SCALE
    _apply_matplotlib_scale()
    return _UI_SCALE


def set_ui_user_scale(value):
    """Persist and apply a new user UI scale. Returns the value applied."""
    global _UI_USER_SCALE
    app = QApplication.instance()
    value = min(max(float(value), UI_SCALE_MIN), UI_SCALE_MAX)
    QSettings('HyperCube', 'HyperCube').setValue('ui/scale', value)
    _UI_USER_SCALE = value
    if app is not None:
        init_ui_scale(app)
        load_stylesheet(app, 'QDarkOrange_style.qss')
    return _UI_USER_SCALE


def ui_user_scale():
    """The user's current UI scale preference."""
    return _UI_USER_SCALE


def scale_stylesheet(style):
    """Rewrite the .qss's hardcoded pixel sizes for the current UI scale.

    Font sizes become **points** so they follow the platform font and the
    display's scale factor; layout constraints (min/max width & height) are
    scaled in place. Borders, padding and corner radii are left alone so the
    theme keeps its crisp hairlines.
    """
    def _font(m):
        # The theme's font sizes are relative to its 9 px button text.
        return f"font-size: {round(float(m.group(1)) / 9.0 * ui_font_pt('small'), 1)}pt"

    def _dim(m):
        return f'{m.group(1)}: {ui_px(m.group(2))}px'

    style = re.sub(r'font-size:\s*([0-9.]+)px', _font, style)
    # (?<![-\w]) keeps this off `border-width`, `border-top-width`, etc.
    style = re.sub(r'(?<![-\w])(min-width|max-width|min-height|max-height|width|height)'
                   r'\s*:\s*([0-9.]+)px', _dim, style)
    return style


def add_ui_scale_menu(window, view_menu):
    """Add a "UI Scale" submenu (Larger / Smaller / Reset) to a View menu.

    HyperCube already follows the display's scale factor and the platform's UI
    font automatically; this is the manual override on top of that, for dense
    desktop monitors where the automatic size still reads too small. The choice
    is remembered across sessions.
    """
    scale_menu = view_menu.addMenu('UI Scale')

    def _label():
        scale_menu.setTitle(f'UI Scale ({round(ui_user_scale() * 100)}%)')

    def _apply(factor=None, reset=False):
        global _UI_SCALE_NOTICE_SHOWN
        before = ui_user_scale()
        applied = set_ui_user_scale(1.0 if reset else before * factor)
        _label()
        if abs(applied - before) < 1e-6:
            return                      # already at the limit; say nothing
        print(f'UI scale: {round(applied * 100)}%')
        # Say this once per session, not on every keypress.
        if not _UI_SCALE_NOTICE_SHOWN:
            _UI_SCALE_NOTICE_SHOWN = True
            QMessageBox.information(
                window, 'UI Scale',
                f'UI scale set to {round(applied * 100)}%.\n\n'
                'Text and the theme update immediately. Panels that were already '
                'built keep their current row heights until they are rebuilt, so '
                'restart HyperCube to apply the new scale everywhere.\n\n'
                'Ctrl/Cmd + and Ctrl/Cmd - adjust it; Ctrl/Cmd 0 resets.')

    # 'Ctrl+=' as well as 'Ctrl++': on most layouts '+' needs Shift, and users
    # reach for the unshifted key.
    mk = [('Larger', ['Ctrl++', 'Ctrl+='], lambda: _apply(UI_SCALE_STEP)),
          ('Smaller', ['Ctrl+-'], lambda: _apply(1.0 / UI_SCALE_STEP)),
          ('Reset', ['Ctrl+0'], lambda: _apply(reset=True))]
    for text, seqs, slot in mk:
        act = QAction(text, window)
        act.setShortcuts([QKeySequence(q) for q in seqs])
        act.triggered.connect(slot)
        scale_menu.addAction(act)
    _label()
    return scale_menu


def sigma_wl_to_kms(sigma_wl, centroid_wl):
    """Convert a wavelength-space sigma (Å) to velocity dispersion (km/s).

    σ_v = c · σ_λ / λ_obs. Returns NaN if inputs are missing/zero.
    """
    try:
        sigma_wl = float(sigma_wl)
        centroid_wl = float(centroid_wl)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(sigma_wl) or not np.isfinite(centroid_wl) or centroid_wl == 0:
        return np.nan
    return C_KMS * sigma_wl / centroid_wl


def sigma_kms_to_wl(sigma_kms, centroid_wl):
    """Inverse of sigma_wl_to_kms: km/s → wavelength-space sigma (Å)."""
    try:
        sigma_kms = float(sigma_kms)
        centroid_wl = float(centroid_wl)
    except (TypeError, ValueError):
        return np.nan
    if not np.isfinite(sigma_kms) or not np.isfinite(centroid_wl):
        return np.nan
    return sigma_kms * centroid_wl / C_KMS


# ── CSV column units ─────────────────────────────────────────────────────────
# Every exported CSV column that has a physical unit carries that unit in its
# name, and σ is exported as a velocity dispersion (km/s) everywhere (the Å value
# stays recoverable from the companion centroid column). Flux-like quantities
# carry a generic '_flux' token because their true unit is the cube's BUNIT,
# which is written into the CSV's scale/units header block instead.
#
#   _A         Angstrom            _kms   km/s
#   _flux      cube flux unit      _fluxperA  cube flux unit per Angstrom
#   _deg       degrees             _pix   spaxel index (pixels)
#
# `to_export_units()` renames + converts on the way out; `from_export_units()`
# inverts it on the way in and still accepts the pre-units CSVs written by
# earlier versions (σ in Å, with derived *_kms companions).
# The spectral axis is kept in the cube's OWN unit (CUNIT3): Å for optical
# IFUs, µm for JWST and Spitzer IRS. `WAVE_UNIT` is that unit's token; every
# label and the CSV suffixes ('_A' / '_um' / '_nm', '_fluxperA' / …) follow it,
# so an Å cube writes exactly what it always did.
WAVE_UNIT = 'A'
_WAVE_UNITS = {   # token: (display label, CSV/FITS name, length in metres, decimals)
    'A':  ('Å',  'Angstrom', 1e-10, 2),
    'nm': ('nm', 'nm',       1e-9,  3),
    'um': ('µm', 'um',       1e-6,  5),
}
_WAVE_UNIT_ALIASES = {
    'a': 'A', 'aa': 'A', 'angstrom': 'A', 'angstroms': 'A', 'ang': 'A', 'å': 'A',
    '0.1nm': 'A', '1e-10m': 'A',
    'nm': 'nm', 'nanometer': 'nm', 'nanometers': 'nm', 'nanometre': 'nm', '1e-9m': 'nm',
    'um': 'um', 'µm': 'um', 'μm': 'um', 'micron': 'um', 'microns': 'um',
    'micrometer': 'um', 'micrometers': 'um', 'micrometre': 'um', '1e-6m': 'um',
}
WAVE_SUFFIXES = tuple('_' + t for t in _WAVE_UNITS)
UNIT_SUFFIXES = (tuple('_fluxper' + t for t in _WAVE_UNITS)
                 + ('_flux', '_kms', '_deg', '_pix') + WAVE_SUFFIXES)


def parse_wave_unit(text):
    """Token ('A', 'nm', 'um') for a unit string such as CUNIT3, or None."""
    key = str(text or '').strip().lower().replace(' ', '')
    if key in ('', 'none'):
        return None
    return _WAVE_UNIT_ALIASES.get(key)


def wave_unit_from_header(header, axis=3):
    """The spectral unit a cube header declares, defaulting to Å.

    Optical cubes very often omit CUNIT3 (KCWI, older MUSE) and are in Å, so
    a missing card means Å. An unrecognised one is reported and treated as Å
    rather than guessed at.
    """
    raw = header.get(f'CUNIT{axis}') if header is not None else None
    tok = parse_wave_unit(raw)
    if tok is None:
        if raw not in (None, '') and str(raw).strip():
            print(f"Warning: spectral unit CUNIT{axis} = '{raw}' not recognised "
                  f"- labelling the axis in Angstrom.")
        return 'A'
    return tok


def set_wave_unit(token):
    """Install the spectral unit every label and CSV suffix uses."""
    global WAVE_UNIT
    WAVE_UNIT = token if token in _WAVE_UNITS else 'A'
    return WAVE_UNIT


def wave_unit_after_scale(token, factor):
    """Unit of an axis in `token` multiplied by `factor` (µm × 1e4 → Å), or None."""
    try:
        length = _WAVE_UNITS[token][2] / float(factor)
    except Exception:
        return None
    for t, (_, _, m, _) in _WAVE_UNITS.items():
        if abs(length / m - 1) < 1e-6:
            return t
    return None


def wave_label(token=None):
    """Display label of the spectral unit ('Å', 'µm', 'nm')."""
    return _WAVE_UNITS[token or WAVE_UNIT][0]


def wave_unit_name(token=None):
    """Name written to CSV/FITS ('Angstrom', 'um', 'nm')."""
    return _WAVE_UNITS[token or WAVE_UNIT][1]


def wave_decimals(token=None):
    """Decimals that keep a wavelength to ~1 km/s in this unit."""
    return _WAVE_UNITS[token or WAVE_UNIT][3]

# σ columns stored internally in Å → exported in km/s using this centroid column.
SIGMA_KMS_PAIRS = (
    ('Sigma_0', 'Centroid_0'),
    ('Sigma_0_lowlim', 'Centroid_0'),
    ('Sigma_0_highlim', 'Centroid_0'),
    ('Sigma_fit', 'Centroid_fit'),
    ('sigma_init', 'cen_init'),
    ('sigma_fit', 'cen_fit'),
    ('sigma_std', 'cen_fit'),
)
_SIGMA_COLS = {c for c, _ in SIGMA_KMS_PAIRS}

_COL_UNITS = {
    # df_fit — per-spaxel fit results
    'spaxel_x': 'pix', 'spaxel_y': 'pix', 'RA': 'deg', 'Dec': 'deg',
    'amp_init': 'flux', 'amp_fit': 'flux', 'amp_std': 'flux',
    'cen_init': 'A', 'cen_fit': 'A', 'cen_std': 'A',
    'vel_init': 'kms', 'vel_fit': 'kms', 'vel_std': 'kms',
    'rest_wavelength': 'A',
    'sigma_init': 'kms', 'sigma_fit': 'kms', 'sigma_std': 'kms',
    'noise_median': 'flux', 'qa_noise': 'flux',
    # df — line definitions / initial guesses
    'Rest Wavelength': 'A',
    'Amp_0': 'flux', 'Amp_0_lowlim': 'flux', 'Amp_0_highlim': 'flux', 'Amp_fit': 'flux',
    'Centroid_0': 'A', 'Centroid_0_lowlim': 'A', 'Centroid_0_highlim': 'A',
    'Centroid_fit': 'A',
    'Sigma_0': 'kms', 'Sigma_0_lowlim': 'kms', 'Sigma_0_highlim': 'kms', 'Sigma_fit': 'kms',
    # df_cont — continuum regions
    'x1': 'A', 'x2': 'A', 'knots_x': 'A',
    'Slope_0': 'fluxperA', 'Slope_fit': 'fluxperA',
    'Intercept_0': 'flux', 'Intercept_fit': 'flux',
    'knots_y_0': 'flux', 'knots_y_fit': 'flux',
    'poly_coef_0': 'flux', 'poly_coef_fit': 'flux',
    'stellar_V_0': 'kms', 'stellar_V_fit': 'kms',
    'stellar_sigma_0': 'kms', 'stellar_sigma_fit': 'kms',
    # df_stellar — per-spaxel stellar kinematics (pPXF returns km/s already)
    'stellar_V': 'kms', 'stellar_sigma': 'kms',
}

# Units for the per-region columns of df_fit, keyed on the part after
# 'cont_region{N}_'.
_CONT_COL_UNITS = {
    'x_start': 'A', 'x_end': 'A', 'x_int_start': 'A', 'x_int_end': 'A',
    'slope_init': 'fluxperA', 'slope_fit': 'fluxperA',
    'slope_int_init': 'fluxperA', 'slope_int_fit': 'fluxperA',
    'intercept_init': 'flux', 'intercept_fit': 'flux',
    'poly_coef_init': 'flux', 'poly_coef_fit': 'flux',
    'knots_x': 'A', 'knots_y_init': 'flux', 'knots_y_fit': 'flux',
    'stellar_V': 'kms', 'stellar_sigma': 'kms',
}

_CONT_RE = re.compile(r'^(cont_region\d+_)(.+)$')
_CONT_XSTART_RE = re.compile(r'^(cont_region\d+_)x_start$')


def fit_row_cont_prefix(row, region_ID, cont=None):
    """'cont_region{N}_' holding THIS fit row's continuum.

    The kernel numbers regions by their POSITION in df_cont (1-based), not by
    region_ID — the two part ways as soon as a region is deleted (the survivor
    keeps region_ID 1 but sits in row 0). Try the position first; otherwise
    take the one continuum block that is filled in this row (a fit row only
    carries its own region's columns), which also reads CSVs written under
    either convention.
    """
    def _filled(pfx):
        try:
            return np.isfinite(float(row[pfx + 'x_start']))
        except Exception:
            return False
    if isinstance(cont, pd.DataFrame) and 'region_ID' in cont.columns and len(cont):
        pos = np.flatnonzero(pd.to_numeric(cont['region_ID'], errors='coerce').to_numpy()
                             == float(region_ID))
        if len(pos) and _filled(f'cont_region{int(pos[0]) + 1}_'):
            return f'cont_region{int(pos[0]) + 1}_'
    for key in getattr(row, 'index', []):
        m = _CONT_XSTART_RE.match(str(key))
        if m and _filled(m.group(1)):
            return m.group(1)
    return f'cont_region{int(region_ID) + 1}_'


def _csv_unit_base(col):
    """Unit token as tabulated ('A' meaning "the spectral unit"), or None."""
    col = str(col)
    if col in _COL_UNITS:
        return _COL_UNITS[col]
    m = _CONT_RE.match(col)
    if m:
        return _CONT_COL_UNITS.get(m.group(2))
    return None


def csv_unit_for(col):
    """Unit token for an internal column name, or None if it is dimensionless.

    Wavelength-like columns take the current spectral unit (`WAVE_UNIT`):
    'A' / 'fluxperA' for an Å cube, 'um' / 'fluxperum' for a µm cube.
    """
    unit = _csv_unit_base(col)
    if unit == 'A':
        return WAVE_UNIT
    if unit == 'fluxperA':
        return 'fluxper' + WAVE_UNIT
    return unit


def to_export_units(frame):
    """Copy of `frame` with σ converted to km/s and units appended to names."""
    if not isinstance(frame, pd.DataFrame) or frame.empty and not len(frame.columns):
        return frame
    out = frame.copy()
    for sig_col, cen_col in SIGMA_KMS_PAIRS:
        if sig_col in out.columns and cen_col in out.columns:
            out[sig_col] = [sigma_wl_to_kms(s, c)
                            for s, c in zip(out[sig_col], out[cen_col])]
    renames = {}
    for col in out.columns:
        unit = csv_unit_for(col)
        if unit:
            renames[col] = f'{col}_{unit}'
    return out.rename(columns=renames)


def from_export_units(frame):
    """Inverse of `to_export_units`: strip unit suffixes and put σ back in Å.

    Also accepts the older layout (σ in Å plus derived *_kms companions), which
    is detected by a σ column being present both with and without '_kms'.
    """
    if not isinstance(frame, pd.DataFrame):
        return frame
    cols = list(frame.columns)
    out = frame.copy()

    # Old layout: '*_kms' sat alongside the canonical Å column → drop the copy.
    legacy = [c for c in cols
              if str(c).endswith('_kms') and str(c)[:-4] in cols and str(c)[:-4] in _SIGMA_COLS]
    if legacy:
        out = out.drop(columns=legacy)

    renames, to_angstrom, seen_units = {}, [], set()
    for col in out.columns:
        name = str(col)
        for suf in UNIT_SUFFIXES:
            if not name.endswith(suf):
                continue
            base = name[:-len(suf)]
            if _csv_unit_base(base) is None:
                continue                      # not a column we renamed — leave it
            renames[col] = base
            tok = suf[1:].replace('fluxper', '')
            if tok in _WAVE_UNITS:
                seen_units.add(tok)
            if suf == '_kms' and base in _SIGMA_COLS:
                to_angstrom.append(base)
            break
    out = out.rename(columns=renames)
    for sig_col in to_angstrom:
        cen_col = dict(SIGMA_KMS_PAIRS)[sig_col]
        if cen_col in out.columns:
            out[sig_col] = [sigma_kms_to_wl(s, c)
                            for s, c in zip(out[sig_col], out[cen_col])]
    # Which spectral unit the file's wavelength columns were written in (None
    # for a file with none). Values are NOT converted: they are in the unit of
    # the cube they were fitted on, which the loader checks against.
    out.attrs['wave_unit'] = (seen_units.pop() if len(seen_units) == 1 else
                              (None if not seen_units else 'mixed'))
    return out


def check_csv_wave_unit(frames, where=''):
    """Warn when a loaded CSV's wavelength unit differs from the cube's."""
    units = {getattr(f, 'attrs', {}).get('wave_unit') for f in frames} - {None}
    if not units or units == {WAVE_UNIT}:
        return True
    shown = ', '.join(sorted(wave_unit_name(u) if u in _WAVE_UNITS else str(u) for u in units))
    print(f'WARNING: {where or "this CSV"} has wavelengths in {shown}, but the '
          f'open cube is in {wave_unit_name()}. Values are NOT converted - load '
          f'the cube it was fitted on.')
    return False


def sigma_at_spaxel(cx, cy):
    """This spaxel's 1σ measurement errors from ERROR_CUBE, or None if no error
    cube is loaded (the fit then measures the noise empirically)."""
    if ERROR_CUBE is None:
        return None
    try:
        if ERROR_CUBE.ndim == 1:                     # 1D spectrum
            return np.asarray(ERROR_CUBE, dtype=float)
        y = int(np.clip(cy, 0, ERROR_CUBE.shape[1] - 1))
        x = int(np.clip(cx, 0, ERROR_CUBE.shape[2] - 1))
        return np.asarray(ERROR_CUBE[:, y, x], dtype=float)
    except Exception:
        return None


def noise_source_label():
    """Short provenance token for the fit output's `noise_source` column."""
    if ERROR_CUBE is None:
        return None
    return str(ERROR_INFO.get('source') or 'error-cube')


def set_error_cube(sigma, info):
    """Install (or clear, with sigma=None) the measurement-error cube."""
    global ERROR_CUBE, ERROR_INFO
    ERROR_CUBE = sigma
    ERROR_INFO = dict(info or {})
    if sigma is None:
        ERROR_INFO.setdefault('mode', 'empirical')
        ERROR_INFO.setdefault('source', HyperCube_Noise.SRC_EMPIRICAL)


def flux_unit_str(header=None):
    """The cube's flux unit (BUNIT) for the CSV units block; 'unknown' if absent."""
    hdr = header if header is not None else FITS_HEADER
    try:
        bunit = str(hdr.get('BUNIT', '')).strip() if hdr is not None else ''
    except Exception:
        bunit = ''
    return bunit or 'unknown'


def convert_velocity_to_centroid(velocity_constraint, line_name, df, galaxy_redshift):
    """
    Convert velocity-based constraints to centroid-based constraints.
    
    Parameters:
    - velocity_constraint (str): The velocity constraint (e.g., "vel == vel_[sii_1]")
    - line_name (str): The current line for which we're modifying the constraints
    - df (DataFrame): The DataFrame containing line information
    - galaxy_redshift (float): The galaxy's redshift (z)
    
    Returns:
    - str: A new centroid-based constraint.
    """
    # Extract the reference line from an EXACT velocity tie ("vel == vel_[B]").
    # Anchored at the end so windowed/one-sided forms ("vel == vel_[B] +- 300",
    # "vel <= vel_[B] + 300") are left untouched here and handled later as a
    # bounded centroid offset in add_dataframe_constraints_to_params.
    match = re.match(r"\s*vel\s*==\s*vel_\[(.*)\]\s*$", velocity_constraint)
    if not match:
        return velocity_constraint  # Return unchanged if not an exact tie

    ref_line_name = match.group(1).strip()

    # Get rest wavelengths of the current and reference lines
    current_rest_wl = np.float64(df.loc[df['Line_Name'] == line_name, 'Rest Wavelength'].values[0])
    ref_rest_wl = np.float64(df.loc[df['Line_Name'] == ref_line_name, 'Rest Wavelength'].values[0])

    # Ensure the reference line exists
    if not ref_rest_wl:
        raise ValueError(f"Reference line {ref_line_name} not found in DataFrame.")

    # Convert velocity to centroid relation
    ref_cen_param = f"cen_[{ref_line_name}]"
    current_cen_param = "cen"

    # Centroid relation: λ_obs = λ_rest * (1 + z) * (1 + v/c)
    # Since v_ref == v_current, we derive:
    centroid_relation = f"{current_cen_param} == {ref_cen_param} * {current_rest_wl / ref_rest_wl:.6f}"

    return centroid_relation

def update_constraints_with_velocity(df, galaxy_redshift):
    """
    Update DataFrame constraints by converting velocity constraints to centroid constraints.
    
    Parameters:
    - df (DataFrame): Input DataFrame with Gaussian fitting information.
    - galaxy_redshift (float): The galaxy redshift.
    
    Returns:
    - DataFrame: Updated DataFrame with corrected centroid constraints.
    """
    updated_constraints = []

    for idx, row in df.iterrows():
        line_name = row['Line_Name']
        rest_wavelength = np.float64(row['Rest Wavelength'])
        constraints = row['constraints']

        # Normalize to a list of strings: a row may hold NaN (never set), a
        # stringified list (from CSV load), or already a list.
        if isinstance(constraints, str):
            try:
                parsed = ast.literal_eval(constraints)
                constraints = parsed if isinstance(parsed, list) else []
            except (ValueError, SyntaxError):
                constraints = []
        elif not isinstance(constraints, list):
            constraints = []
        constraints = [str(c) for c in constraints]
        while len(constraints) < 5:
            constraints.append('')
        constraints = constraints[:5]

        wl_emitted_redshift = rest_wavelength * (1 + galaxy_redshift)

        # If 'vel' appears in constraints, process it
        if any('vel' in c for c in constraints):
            new_constraints = [
                convert_velocity_to_centroid(c, line_name, df, galaxy_redshift) if 'vel' in c else c
                for c in constraints
            ]
        else:
            new_constraints = constraints

        print(f'centroid constraint converted from velocity: {new_constraints}')
        updated_constraints.append(new_constraints)

    # Update the DataFrame
    df['constraints'] = updated_constraints
    return df


def _apply_velocity_constraint(found_op, right_side, line_id, df, params):
    """Translate a velocity tie/window/one-sided constraint into a bounded
    additive centroid offset.

    The fit has no `vel` parameter, so a constraint on the velocity *difference*
    between this line (A) and a reference (B) is realised on the centroid as

        cen_A = (restA / restB) * cen_B + offset

    where the helper parameter `offset` carries a [min, max] box bound that
    encodes the allowed Δv interval (Δv = vel_A − vel_B, km/s). Δλ = λ_A · Δv/c.

    Recognised right-hand sides:
        vel_[B]          → exact tie (Δv = 0)
        vel_[B] +- D     → symmetric window |Δv| ≤ D            (use with ==)
        vel_[B] LO..HI   → explicit signed interval LO ≤ Δv ≤ HI (use with ==)
        vel_[B] + D      → one-sided threshold +D               (use with <=/>=)
        vel_[B] - D      → one-sided threshold −D               (use with <=/>=)

    The interval form is what keeps a one-sided constraint from *loosening* the
    fit: `vel <= vel_[B] + 0` says "blueward of B" but leaves the blue side open
    all the way to the edge of the fit window, whereas `vel == vel_[B] -1500..0`
    says blueward by at most 1500 km/s.

    A two-sided *minimum* separation (|Δv| ≥ D) is intentionally NOT supported:
    it is a disconnected feasible region (a forbidden band around 0) that
    box-bounded least-squares cannot represent in a single fit. Use a one-sided
    form (pick the sign) instead. Returns True if applied.
    """
    C_KMS = 299792.458
    if '_[' not in right_side or ']' not in right_side:
        return False
    ref_name = _ref_line_name(right_side)
    cen_self = f'cen{line_id + 1}'
    if cen_self not in params:
        return False
    try:
        other = df[df['Line_Name'] == ref_name].iloc[0]
        cen_ref = f"cen{int(other['Line_ID']) + 1}"
    except (IndexError, KeyError, ValueError):
        return False
    if cen_ref not in params:
        return False

    # Rest-wavelength ratio → the "same velocity" centroid mapping.
    try:
        restA = float(df.loc[df['Line_ID'] == line_id, 'Rest Wavelength'].iloc[0])
        restB = float(other['Rest Wavelength'])
        ratio = (restA / restB) if (np.isfinite(restA) and np.isfinite(restB)
                                    and restA > 0 and restB > 0) else 1.0
    except Exception:
        ratio = 1.0

    # Wavelength scale (Å per km/s) at line A's observed position.
    lam = float(params[cen_self].value)
    if not (np.isfinite(lam) and lam > 0):
        lam = float(params[cen_ref].value) * ratio
    if not (np.isfinite(lam) and lam > 0):
        return False

    def dlam(dv):
        return lam * dv / C_KMS

    # Generous wavelength span for the "open" side of a one-sided bound.
    spans, r = [], 1
    while f'x{r}_start' in params and f'x{r}_end' in params:
        spans += [float(params[f'x{r}_start'].value), float(params[f'x{r}_end'].value)]
        r += 1
    edge = (max(spans) - min(spans)) if spans else 1000.0
    if not (np.isfinite(edge) and edge > 0):
        edge = 1000.0

    # After the LAST ']': the reference name can itself contain brackets
    # ('vel_[[N II]_6548] +- 300'); splitting at the first one cut it short, so
    # every tie to a forbidden line failed to parse and was silently dropped.
    tail = right_side.rsplit(']', 1)[1].strip()
    try:
        if tail.startswith('+-') or tail.startswith('±'):
            numstr = tail[2:] if tail.startswith('+-') else tail[1:]
            amp = abs(dlam(abs(float(numstr.replace(' ', '')))))
            lo, hi = -amp, amp
        elif '..' in tail:
            lo_kms, hi_kms = (s.strip() for s in tail.split('..', 1))
            lo, hi = dlam(float(lo_kms)), dlam(float(hi_kms))
        elif tail == '':
            lo = hi = 0.0
        else:
            thr = dlam(float(tail.replace(' ', '')))   # signed km/s
            if found_op in ('<=', '<'):
                lo, hi = -edge, thr
            elif found_op in ('>=', '>'):
                lo, hi = thr, edge
            else:                                       # '==' with a fixed offset
                lo = hi = thr
    except (ValueError, IndexError):
        return False
    if lo > hi:
        lo, hi = hi, lo

    offset_name = f'offset_vel_{cen_self}_{cen_ref}'
    init = min(max(0.0, lo), hi)
    # A sided interval ("blueward of the core") has one wall at Δv = 0, which is
    # exactly where the zero-separation start lands. lmfit maps a doubly-bounded
    # parameter through arcsin, whose derivative vanishes at the wall, so the
    # first Jacobian column there is ~0 and the minimiser has to claw its way
    # off. It does get off (verified), just slower — starting a hair inside
    # costs nothing and skips the problem.
    if lo < hi:
        nudge = min(0.01 * (hi - lo), abs(dlam(25.0)))
        if nudge > 0:
            init = min(max(init, lo + nudge), hi - nudge)
    # A zero-width interval (an exact tie) is a fixed offset, not a bounded one:
    # lmfit rejects min == max outright. The normal pipeline rewrites exact ties
    # to a centroid ratio in update_constraints_with_velocity long before they
    # reach here, but the parser has to stand on its own for anything that calls
    # it directly.
    if lo == hi:
        if offset_name not in params:
            params.add(offset_name, value=lo, vary=False)
        else:
            params[offset_name].set(value=lo, min=-np.inf, max=np.inf, vary=False)
    elif offset_name not in params:
        params.add(offset_name, value=init, min=lo, max=hi, vary=True)
    else:
        params[offset_name].set(value=init, min=lo, max=hi, vary=True)
    params[cen_self].expr = f'{ratio:.8f} * {cen_ref} + {offset_name}'
    print(f"Velocity constraint: {cen_self} = {ratio:.4f}*{cen_ref} + offset "
          f"∈ [{lo:.4f}, {hi:.4f}] {wave_label()}")
    return True


def _parse_ratio_range(text):
    """'LO..HI' -> (lo, hi) floats, or None if `text` is not a range.

    'inf' is accepted on either side, so `1..inf` is "at least as large as",
    the open-ended form the historical `sigma >= sigma_[core]` expressed.
    """
    if '..' not in str(text):
        return None
    lo_s, hi_s = (s.strip() for s in str(text).split('..', 1))
    try:
        lo, hi = float(lo_s), float(hi_s)
    except ValueError:
        return None
    if np.isnan(lo) or np.isnan(hi):
        return None
    return (hi, lo) if lo > hi else (lo, hi)


def _apply_ratio_range(param1_name, param2_name, lo, hi, params, label=''):
    """A == r · B with the ratio r bounded to [lo, hi].

    The ratio is seeded from the two parameters' own initial values, NOT from a
    fixed constant. That matters: a hardcoded start (the 0.9 the plain `<=`
    branch below uses) puts a broad component at ~0.9x its core's width no
    matter what the user asked for, and the two components collapse onto each
    other before the fit begins. Seeding at σ_broad/σ_core keeps the intended
    separation.
    """
    try:
        v1 = float(params[param1_name].value)
        v2 = float(params[param2_name].value)
    except (TypeError, ValueError):
        return False
    init = v1 / v2 if (np.isfinite(v1) and np.isfinite(v2) and v2 != 0) else np.nan
    if not np.isfinite(init):
        # No usable guess — start at the low end, or midway in a finite box.
        init = lo if not np.isfinite(hi) else 0.5 * (lo + hi)
    init = max(init, lo)
    if np.isfinite(hi):
        init = min(init, hi)
        if lo < hi:                       # keep off the arcsin-transform walls
            nudge = 0.01 * (hi - lo)
            init = min(max(init, lo + nudge), hi - nudge)
    ratio_name = f'ratio_{param1_name}_{param2_name}'
    if lo == hi:
        if ratio_name not in params:
            params.add(ratio_name, value=lo, vary=False)
        else:
            params[ratio_name].set(value=lo, min=-np.inf, max=np.inf, vary=False)
    elif ratio_name not in params:
        params.add(ratio_name, value=init, min=lo, max=hi, vary=True)
    else:
        params[ratio_name].set(value=init, min=lo, max=hi, vary=True)
    params[param1_name].expr = f'{ratio_name} * {param2_name}'
    print(f"{label or 'Ratio'} constraint: {param1_name} = {ratio_name} * {param2_name}, "
          f"{ratio_name} ∈ [{lo:g}, {hi:g}] (init {init:g})")
    return True


def _apply_flux_constraint(found_op, right_side, line_id, df, params):
    """Constrain a line's integrated Gaussian FLUX relative to another line's.

    There is no `flux` parameter — flux = amp · σ · √(2π), so a flux relation is
    realised as an amplitude expression carrying the σ ratio:

        flux_A == k · flux_B   →   amp_A = k · amp_B · σ_B / σ_A

    Because it uses the *fitted* σ's, the flux ratio is exact even when the two
    lines have different or freely-varying widths (the √(2π) cancels). Useful for
    fixed atomic ratios, e.g. [N II] 6584/6548 = 2.94.

    Recognised right-hand side:  [factor *] flux_[OtherLine], where `factor` is a
    single number (==, <=/<, >=/>) or a `lo..hi` RANGE for a two-sided bound, e.g.
    the density-sensitive [S II] doublet  flux == 0.44..1.45 * flux_[[S II]_6731].
    Returns True if applied, False otherwise.
    """
    if '_[' not in right_side or ']' not in right_side:
        return False
    ref_name = _ref_line_name(right_side)
    if ref_name is None:
        return False
    amp_self, sig_self = f'amp{line_id + 1}', f'sigma{line_id + 1}'
    if amp_self not in params or sig_self not in params:
        return False
    try:
        other = df[df['Line_Name'] == ref_name].iloc[0]
        oid = int(other['Line_ID'])
    except (IndexError, KeyError, ValueError):
        return False
    amp_ref, sig_ref = f'amp{oid + 1}', f'sigma{oid + 1}'
    if amp_ref not in params or sig_ref not in params:
        return False

    # Factor token: a single number, OR a 'lo..hi' RANGE for a two-sided
    # (windowed) flux-ratio bound — e.g. the density-sensitive [S II] doublet
    # flux_[6716]/flux_[6731] ∈ [0.44, 1.45]. The token is the part of the RHS
    # that is not the flux_[...] reference.
    factor_tok = None
    for tok in (t.strip() for t in right_side.split('*')):
        if tok and '_[' not in tok:
            factor_tok = tok
            break
    try:
        if factor_tok is None:
            lo = hi = 1.0
        elif '..' in factor_tok:
            a, b = factor_tok.split('..')
            lo, hi = float(a), float(b)
        else:
            lo = hi = float(factor_tok)
    except ValueError:
        return False
    if lo > hi:
        lo, hi = hi, lo

    # amp_A = r · amp_B · σ_B/σ_A  ⇒  flux_A/flux_B = r  (the √2π and σ cancel).
    sigratio = f'{amp_ref} * {sig_ref} / {sig_self}'

    if lo != hi:
        # Two-sided bound: a single ratio parameter r ∈ [lo, hi] (op ignored).
        rname = f'fluxr_{amp_self}_{amp_ref}'
        init = min(max(1.0, lo), hi)
        if rname not in params:
            params.add(rname, value=init, min=lo, max=hi, vary=True)
        else:
            params[rname].set(value=init, min=lo, max=hi, vary=True)
        params[amp_self].expr = f'{rname} * {sigratio}'
        print(f"Flux constraint: flux[{amp_self}]/flux[{amp_ref}] ∈ [{lo:g}, {hi:g}]")
        return True

    base = f'{lo:.8g} * {sigratio}'      # fixed ratio (lo == hi)
    if found_op == '==':
        params[amp_self].expr = base
    elif found_op in ('<=', '<'):
        rname = f'fluxr_{amp_self}_{amp_ref}'
        if rname not in params:
            params.add(rname, value=0.9, min=0.0, max=1.0, vary=True)
        params[amp_self].expr = f'{rname} * ({base})'
    elif found_op in ('>=', '>'):
        rname = f'fluxr_{amp_ref}_{amp_self}'
        if rname not in params:
            params.add(rname, value=0.9, min=0.0, max=1.0, vary=True)
        params[amp_self].expr = f'({base}) / {rname}'
    else:
        return False
    print(f"Flux constraint: flux[{amp_self}] {found_op} {lo:g}*flux[{amp_ref}] "
          f"→ {amp_self} = {params[amp_self].expr}")
    return True


def add_dataframe_constraints_to_params(df, params):
    """
    Adds constraints to lmfit Parameters object, using:
    - Additive offsets for centroid inequalities (cen1 >= cen2 → cen1 = cen2 + offset)
    - Multiplicative ratios for all other inequalities (amp1 >= amp2 → amp1 = amp2 * ratio)
    - Direct expressions for equality constraints
    """
    if 'constraints' not in df.columns:
        print("Warning: 'constraints' column not found in DataFrame.")
        return

    for index, row in df.iterrows():
        line_id = int(row['Line_ID'])
        line_name = row['Line_Name']
        constraints_list_str = row['constraints']

        try:
            # Parse constraints string into list
            if isinstance(constraints_list_str, str):
                constraints_list = ast.literal_eval(constraints_list_str)
            elif isinstance(constraints_list_str, list):
                constraints_list = constraints_list_str
            else:
                constraints_list = ['', '', '', '', '']

            if not isinstance(constraints_list, list) or len(constraints_list) != 5:
                print(f"Warning: Invalid constraints format for Line_ID {line_id} ({line_name}): {constraints_list_str}")
                continue

            for constraint in constraints_list:
                constraint = constraint.strip()
                if not constraint:
                    continue

                # Split into left and right parts of the main operator
                operators = ['<=', '<', '>=', '>', '==']
                found_op = None
                for op in operators:
                    if op in constraint:
                        parts = constraint.split(op, 1)
                        found_op = op
                        break

                if not found_op:
                    print(f"Warning: Unsupported constraint format (no valid operator): {constraint}")
                    continue

                left_side = parts[0].strip()
                right_side = parts[1].strip()

                # Parse left side parameter
                param1_base = ''.join(filter(str.isalpha, left_side)).lower()
                param1_num = line_id + 1
                param1_name = f"{param1_base}{param1_num}"

                # VELOCITY constraints (tie / symmetric window / one-sided bound).
                # There is no `vel` parameter — these are realised as a bounded
                # additive offset on the centroid. Handle before the param check.
                if param1_base == 'vel':
                    if not _apply_velocity_constraint(found_op, right_side, line_id, df, params):
                        print(f"Warning: could not parse velocity constraint: {constraint}")
                    continue

                # FLUX constraints (integrated Gaussian flux). There is no `flux`
                # parameter — realised as an amplitude expression carrying the σ
                # ratio (flux = amp·σ·√2π). Handle before the param check.
                if param1_base == 'flux':
                    if not _apply_flux_constraint(found_op, right_side, line_id, df, params):
                        print(f"Warning: could not parse flux constraint: {constraint}")
                    continue

                if param1_name not in params:
                    print(f"Warning: Parameter not found in params: {param1_name}")
                    continue

                # SPECIAL CASE: Centroid inequalities use additive offsets
                if param1_base == 'cen' and found_op in ['>=', '>', '<=', '<']:
                    if '_[' in right_side and ']' in right_side:
                        # Reference to another line's centroid
                        param2_base = ''.join(filter(str.isalpha, right_side.split('_[')[0])).lower()
                        other_line_name = _ref_line_name(right_side)

                        try:
                            other_row = df[df['Line_Name'] == other_line_name].iloc[0]
                            other_line_id = int(other_row['Line_ID'])
                            param2_num = other_line_id + 1
                            param2_name = f"{param2_base}{param2_num}"
                            
                            if param2_name not in params:
                                print(f"Warning: Parameter not found in params: {param2_name}")
                                continue

                            # Get current centroid values
                            cen1_init = params[param1_name].value
                            cen2_init = params[param2_name].value
                            
                            # Calculate initial offset value (ensure it's positive)
                            initial_offset = max(0.1, abs(cen1_init - cen2_init))
                            
                            # Determine max offset based on spectral range constraints
                            if found_op in ['>=', '>']:
                                # cen1 >= cen2 → cen1 = cen2 + offset
                                # Max offset should keep cen1 within x1_end
                                if 'x1_end' in params:
                                    max_offset = max(initial_offset, params['x1_end'].value - cen2_init)
                                else:
                                    max_offset = 100.0  # fallback
                                
                                offset_name = f"offset_{param2_name}_{param1_name}"
                                if offset_name not in params:
                                    params.add(
                                        offset_name,
                                        value=initial_offset,
                                        min=0.0,
                                        max=max_offset,
                                        vary=True
                                    )
                                params[param1_name].expr = f"{param2_name} + {offset_name}"
                                print(f"Centroid constraint: {param1_name} >= {param2_name} "
                                      f"(offset={initial_offset:.1f}, max={max_offset:.1f})")
                            
                            elif found_op in ['<=', '<']:
                                # cen1 <= cen2 → cen1 = cen2 - offset
                                # Max offset should keep cen1 within x1_start
                                if 'x1_start' in params:
                                    max_offset = max(initial_offset, cen2_init - params['x1_start'].value)
                                else:
                                    max_offset = 100.0  # fallback
                                
                                offset_name = f"offset_{param1_name}_{param2_name}"
                                if offset_name not in params:
                                    params.add(
                                        offset_name,
                                        value=initial_offset,
                                        min=0.0,
                                        max=max_offset,
                                        vary=True
                                    )
                                params[param1_name].expr = f"{param2_name} - {offset_name}"
                                print(f"Centroid constraint: {param1_name} <= {param2_name} "
                                      f"(offset={initial_offset:.1f}, max={max_offset:.1f})")
                        
                        except (IndexError, KeyError) as e:
                            print(f"Warning: Could not find line '{other_line_name}' for constraint: {constraint} - {e}")
                    else:
                        print(f"Warning: Centroid constraint must reference another line: {constraint}")
                    continue

                # SPECIAL CASE: a BOUNDED RATIO to another line's parameter,
                # 'sigma == 1.5..4 * sigma_[core]'. One relation expresses both
                # sides of a range, which two inequalities cannot: only one
                # `.expr` can be assigned per parameter, so 'sigma >= …' plus
                # 'sigma <= …' would silently keep whichever came last.
                # Handled before the inequality branches so the '..' is not
                # mistaken for a plain multiplicative factor.
                if (found_op == '==' and '_[' in right_side and ']' in right_side
                        and '*' in right_side):
                    factor_text, ref_text = [s.strip() for s in right_side.split('*', 1)]
                    # Tolerate the operands in either order ('1..2 * amp_[X]'
                    # and 'amp_[X] * 1..2' mean the same thing).
                    if '_[' in factor_text:
                        factor_text, ref_text = ref_text, factor_text
                    ratio_range = _parse_ratio_range(factor_text)
                    if ratio_range is not None:
                        other_line_name = _ref_line_name(ref_text)
                        param2_base = ''.join(filter(
                            str.isalpha, ref_text.split('_[')[0])).lower()
                        try:
                            other_row = df[df['Line_Name'] == other_line_name].iloc[0]
                            param2_name = f"{param2_base}{int(other_row['Line_ID']) + 1}"
                        except (IndexError, KeyError, ValueError):
                            print(f"Warning: Could not find line '{other_line_name}' "
                                  f"for constraint: {constraint}")
                            continue
                        if param2_name not in params:
                            print(f"Warning: Parameter not found in params: {param2_name}")
                            continue
                        if not _apply_ratio_range(param1_name, param2_name,
                                                  ratio_range[0], ratio_range[1],
                                                  params, label=param1_base.capitalize()):
                            print(f"Warning: could not apply bounded ratio: {constraint}")
                        continue

                # SPECIAL CASE: Sigma inequalities use additive offsets.
                # The ratio method (default) always initialises at ratio=0.9,
                # making σ_b ≈ σ_core and collapsing the two components.
                # Additive reparameterisation (σ_b = σ_core + δ, δ≥0) seeds
                # δ from the user's initial-guess difference, so the broad
                # component starts at its intended width.
                if param1_base == 'sigma' and found_op in ['>=', '>', '<=', '<']:
                    if '_[' in right_side and ']' in right_side and '*' not in right_side:
                        other_line_name = _ref_line_name(right_side)
                        try:
                            other_row = df[df['Line_Name'] == other_line_name].iloc[0]
                            other_line_id = int(other_row['Line_ID'])
                            param2_name = f"sigma{other_line_id + 1}"

                            if param2_name not in params:
                                print(f"Warning: Parameter not found in params: {param2_name}")
                            else:
                                sig1_init = params[param1_name].value
                                sig2_init = params[param2_name].value

                                if found_op in ['>=', '>']:
                                    # σ1 >= σ2  →  σ1 = σ2 + δ,  δ ≥ 0
                                    delta_init = max(0.0, sig1_init - sig2_init)
                                    sig1_max = params[param1_name].max
                                    delta_max = (float(sig1_max)
                                                 if sig1_max is not None and np.isfinite(float(sig1_max))
                                                 else max(delta_init * 10, sig2_init * 5, 1.0))
                                    offset_name = f"offset_{param2_name}_{param1_name}"
                                    if offset_name not in params:
                                        params.add(offset_name, value=delta_init,
                                                    min=0.0, max=delta_max, vary=True)
                                    params[param1_name].expr = f"{param2_name} + {offset_name}"
                                    print(f"Sigma constraint: {param1_name} >= {param2_name} "
                                          f"(delta_init={delta_init:.4f}, max={delta_max:.4f})")
                                elif found_op in ['<=', '<']:
                                    # σ1 <= σ2  →  σ1 = σ2 - δ,  δ ≥ 0
                                    delta_init = max(0.0, sig2_init - sig1_init)
                                    sig2_max = params[param2_name].max
                                    delta_max = (float(sig2_max)
                                                 if sig2_max is not None and np.isfinite(float(sig2_max))
                                                 else max(delta_init * 10, sig1_init * 5, 1.0))
                                    offset_name = f"offset_{param1_name}_{param2_name}"
                                    if offset_name not in params:
                                        params.add(offset_name, value=delta_init,
                                                    min=0.0, max=delta_max, vary=True)
                                    params[param1_name].expr = f"{param2_name} - {offset_name}"
                                    print(f"Sigma constraint: {param1_name} <= {param2_name} "
                                          f"(delta_init={delta_init:.4f}, max={delta_max:.4f})")
                        except (IndexError, KeyError) as e:
                            print(f"Warning: Could not find line '{other_line_name}' "
                                  f"for sigma constraint: {constraint} - {e}")
                    else:
                        print(f"Warning: Sigma inequality must reference another line "
                              f"without a multiplicative factor: {constraint}")
                    continue

                # DEFAULT CASE: Non-centroid parameters use ratio method
                # Parse right side (could be simple parameter or complex expression)
                if '_[' in right_side and ']' in right_side:
                    # Case 1: Reference to another line parameter (e.g., amp_[Halpha_c1])
                    param2_base = ''.join(filter(str.isalpha, right_side.split('_[')[0])).lower()
                    other_line_name = _ref_line_name(right_side)

                    try:
                        other_row = df[df['Line_Name'] == other_line_name].iloc[0]
                        other_line_id = int(other_row['Line_ID'])
                        param2_num = other_line_id + 1
                        param2_name = f"{param2_base}{param2_num}"
                        
                        if param2_name not in params:
                            print(f"Warning: Parameter not found in params: {param2_name}")
                            continue
                            
                        # Handle multiplicative factors
                        if '*' in right_side:
                            left_part, right_part = [x.strip() for x in right_side.split('*')]
                        
                            # Check which part is numeric and which is the parameter
                            if left_part.replace('.', '', 1).isdigit():
                                factor = float(left_part)
                                expr = f"{factor} * {param2_name}"
                            elif right_part.replace('.', '', 1).isdigit():
                                factor = float(right_part)
                                expr = f"{factor} * {param2_name}"
                            else:
                                print(f"Warning: Could not parse factor in constraint: {constraint}")
                                continue
                        else:
                            expr = param2_name
                            
                        # Apply the constraint
                        if found_op in ['<=', '<']:
                            # For A <= B, we express A = factor * B where factor <= 1
                            factor_name = f"ratio_{param1_name}_{param2_name}"
                            if factor_name not in params:
                                params.add(factor_name, value=0.9, min=0.0, max=1.0, vary=True)
                            params[param1_name].expr = f"{factor_name} * {expr}"
                            print(f"Constraint added: {param1_name} <= {expr} (using factor {factor_name})")
                        elif found_op in ['>=', '>']:
                            # For A >= B, we express A = B / factor where factor <= 1
                            factor_name = f"ratio_{param2_name}_{param1_name}"
                            if factor_name not in params:
                                params.add(factor_name, value=0.9, min=0.0, max=1.0, vary=True)
                            params[param1_name].expr = f"{expr} / {factor_name}"
                            print(f"Constraint added: {param1_name} >= {expr} (using factor {factor_name})")
                        elif found_op == '==':
                            params[param1_name].expr = expr
                            print(f"Constraint added: {param1_name} == {expr}")
                            
                    except (IndexError, KeyError):
                        print(f"Warning: Could not find line '{other_line_name}' for constraint: {constraint}")
                
                elif any(op in right_side for op in ['+', '-', '*', '/']):
                    # Case 2: Mathematical expression (e.g., "0.1 * amp_[Halpha_c1]")
                    try:
                        # Find all parameter references in the expression
                        expr_parts = right_side.split()
                        parsed_expr = []
                        
                        for part in expr_parts:
                            if '_[' in part and ']' in part:
                                # It's a parameter reference
                                param_base = ''.join(filter(str.isalpha, part.split('_[')[0])).lower()
                                other_line_name = _ref_line_name(part)

                                other_row = df[df['Line_Name'] == other_line_name].iloc[0]
                                other_line_id = int(other_row['Line_ID'])
                                param_num = other_line_id + 1
                                param_name = f"{param_base}{param_num}"
                                
                                if param_name not in params:
                                    print(f"Warning: Parameter not found in params: {param_name}")
                                    raise ValueError
                                    
                                parsed_expr.append(param_name)
                            else:
                                parsed_expr.append(part)
                                
                        expr = ' '.join(parsed_expr)
                        
                        # Apply the constraint
                        if found_op in ['<=', '<']:
                            factor_name = f"ratio_{param1_name}_expr_{hash(expr)}"[:30]
                            if factor_name not in params:
                                params.add(factor_name, value=0.9, min=0.0, max=1.0, vary=True)
                            params[param1_name].expr = f"{factor_name} * ({expr})"
                            print(f"Constraint added: {param1_name} <= {expr} (using factor {factor_name})")
                        elif found_op in ['>=', '>']:
                            factor_name = f"ratio_expr_{hash(expr)}_{param1_name}"[:30]
                            if factor_name not in params:
                                params.add(factor_name, value=1.1, min=1.0, max=10.0, vary=True)
                            params[param1_name].expr = f"({expr}) / {factor_name}"
                            print(f"Constraint added: {param1_name} >= {expr} (using factor {factor_name})")
                        elif found_op == '==':
                            params[param1_name].expr = f"({expr})"
                            print(f"Constraint added: {param1_name} == {expr}")
                            
                    except (ValueError, IndexError, KeyError):
                        print(f"Warning: Could not parse complex expression in constraint: {constraint}")
                
                else:
                    print(f"Warning: Unsupported right side format in constraint: {constraint}")

        except (ValueError, SyntaxError) as e:
            print(f"Warning: Could not parse constraints string for Line_ID {line_id} ({line_name}): {constraints_list_str} - {e}")

    # Two constraints on the same parameter (a K-group sigma tie appended after
    # Smart Constraints' bounded ratio, say) both assign `.expr`; the last one
    # wins and the earlier one's helper is left referenced by nothing. A varying
    # parameter that no expression uses contributes an all-zero Jacobian column,
    # which makes the covariance singular and every reported uncertainty on the
    # fit untrustworthy — so freeze the orphans.
    #
    # Only `offset_*` / `ratio_*` are considered. Those prefixes are used
    # exclusively by the helpers created above, and a helper exists solely to be
    # referenced by an expression, so one that appears in none is dead.
    live_exprs = ' '.join(p.expr for p in params.values() if p.expr)
    for name in list(params):
        if not (name.startswith('offset_') or name.startswith('ratio_')):
            continue
        if params[name].vary and name not in live_exprs:
            # Freeze at the current value, not at 0: a ratio of 0 would be a
            # meaningful (and wrong) number if anything later re-referenced it.
            params[name].set(vary=False)
            print(f"Constraint helper {name} is unused (overridden by a later "
                  f"constraint on the same parameter) — frozen.")


def generalized_model(x, slope, intercept, *gaussian_params):
    """
    Generalized Gaussian model for N Gaussians.
    :param x: Wavelength data.
    :param slope: Continuum slope.
    :param intercept: Continuum intercept.
    :param gaussian_params: Model parameters for N Gaussians [Amp_0, Centroid_0, Sigma_0, ...]
    """
    model = slope * x + intercept  # Linear model for continuum
    num_gaussians = len(gaussian_params) // 3
    for i in range(num_gaussians):
        amp = gaussian_params[3 * i]
        centroid = gaussian_params[3 * i + 1]
        sigma = gaussian_params[3 * i + 2]
        model += amp * np.exp(-(x - centroid)**2 / (2 * sigma**2))

    return model

# def load_stylesheet(app, filename):
#     with open(filename, 'r') as f:
#         style = f.read()
#         app.setStyleSheet(style)

# Apply PyQt5-like styling to Matplotlib
def _fmt(value, sig=4):
    """Format a numeric value for button display.
    Uses scientific notation when the absolute value is < 0.001 or >= 1e6,
    otherwise uses up to `sig` significant figures.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if v == 0:
        return "0"
    if abs(v) < 0.001 or abs(v) >= 1e5:
        return f"{v:.{sig-1}e}"
    return f"{v:.{sig}g}"


def _fmt_param(value, col_name):
    """Format a df value for its button, using the column's unit to pick the
    precision. `_fmt`'s significant figures are wrong for a wavelength — 4 s.f.
    of 6592.14 Å is "6592", and the discarded 0.14 Å is ~6 km/s — so anything
    measured in Å gets a fixed 2 decimals instead, and km/s gets 1. Amplitudes
    keep significant figures, since a flux can be 1e-18 or 1e4.
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if np.isnan(v):
        return ''
    if np.isinf(v):
        return '-inf' if v < 0 else 'inf'
    unit = csv_unit_for(col_name)
    if unit in _WAVE_UNITS:
        return f'{v:.{wave_decimals(unit)}f}'
    if unit == 'kms':
        return f'{v:.1f}'
    return _fmt(v)


def _as_float_list(v):
    """Coerce a knots cell (list, numpy array, or a string like '[1.0, 2.0]'
    from a loaded CSV) into a plain list of floats. Returns [] on failure."""
    if v is None:
        return []
    if isinstance(v, str):
        try:
            v = ast.literal_eval(v)
        except Exception:
            return []
    try:
        return [float(z) for z in v]
    except Exception:
        return []


def _safe_float(v):
    """Best-effort float conversion; returns np.nan on failure."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan



# ── Emission line library ──────────────────────────────────────────────────────
_LINE_LIBRARY = None  # loaded lazily

def _load_line_library():
    """Load LineLibrary.csv from the HyperCube directory.

    Expected columns (exact names):
        wavelength_AA  : float, wavelength in Angstroms (range 770.409 – 10938.086)
        ion            : str,   emission line name
        IP             : float, ionization potential in eV
    """
    global _LINE_LIBRARY
    if _LINE_LIBRARY is not None:
        return _LINE_LIBRARY
    try:
        lib_path = resource_path('LineLibrary.csv')
        _LINE_LIBRARY = pd.read_csv(lib_path,
                                    usecols=['wavelength_AA', 'ion', 'IP'],
                                    dtype={'wavelength_AA': float, 'ion': str, 'IP': float})
        print(f"Loaded line library: {len(_LINE_LIBRARY)} lines from {lib_path}")
    except Exception as e:
        print(f"Could not load LineLibrary.csv: {e}")
        _LINE_LIBRARY = pd.DataFrame(columns=['wavelength_AA', 'ion', 'IP'])
    return _LINE_LIBRARY


def _angstrom_per_wave_unit(token=None):
    """Å in one unit of the current spectral axis (1 for Å, 1e4 for µm)."""
    return _WAVE_UNITS[token or WAVE_UNIT][2] / 1e-10


def _line_library_in_wave_unit():
    """LineLibrary with `wavelength_AA` expressed in the CUBE's spectral unit.

    The column keeps its name so existing consumers (Smart Constraints'
    ionization split) work unchanged; only the values are rescaled.
    """
    lib = _load_line_library()
    k = _angstrom_per_wave_unit()
    if k == 1 or len(lib) == 0:
        return lib
    return lib.assign(wavelength_AA=lib['wavelength_AA'].astype(float) / k)


def line_name_for(ion, rest_wav):
    """'[OIII]_5007' in Å; '[NeII]_12.81' in µm (IR convention)."""
    if WAVE_UNIT == 'A':
        return f'{ion}_{int(round(rest_wav))}'
    return f'{ion}_{rest_wav:.{wave_decimals() - 3}f}'


def _identify_line(obs_wavelength_AA, redshift):
    """Given an observed wavelength and source redshift, identify the nearest line.

    Computes rest_wav = obs_wav / (1 + z), then finds the nearest entry in
    LineLibrary.csv by rest wavelength. The library is in Å; the observed
    wavelength and the returned rest wavelength are in the CUBE's unit
    (`WAVE_UNIT`), so a µm cube is matched against the µm lines.
    Returns (ion_name, rest_wav) or ('', nan) if redshift is missing/invalid.
    """
    try:
        z = float(redshift)
    except (TypeError, ValueError):
        return '', np.nan
    # z <= 0 is legitimate for Galactic sources (nebulae, light echoes) and
    # blueshifted ones; only an unphysical z <= -1 is refused.
    if z <= -1 or not np.isfinite(z):
        return '', np.nan

    lib = _load_line_library()
    if len(lib) == 0:
        return '', np.nan

    k = _angstrom_per_wave_unit()
    rest_wav = obs_wavelength_AA * k / (1.0 + z)
    wavs = lib['wavelength_AA'].values.astype(float)
    idx = np.argmin(np.abs(wavs - rest_wav))
    ion_name   = str(lib.iloc[idx]['ion'])
    nearest_wav = float(wavs[idx]) / k
    return ion_name, nearest_wav


def apply_mpl_qss_style(fig, ax, line, adjust_margins=True):
    """Apply HyperCube's unified studio dark theme to a Matplotlib figure and axes."""
    fig.patch.set_facecolor('#181b22')
    ax.set_facecolor('#12151c')

    ax.xaxis.label.set_color('#94a3b8')
    ax.yaxis.label.set_color('#94a3b8')
    ax.title.set_color('#cbd5e1')

    ax.tick_params(axis='x', colors='#94a3b8', labelsize=ui_fs(8.5))
    ax.tick_params(axis='y', colors='#94a3b8', labelsize=ui_fs(8.5))

    for spine in ax.spines.values():
        spine.set_edgecolor('#2b3242')
        spine.set_linewidth(0.8)

    ax.grid(color='#222836', linestyle='--', linewidth=0.5, alpha=0.8)

    if line is not None:
        line.set_color('#f1f5f9')
        line.set_linewidth(0.85)

    if adjust_margins:
        fig.subplots_adjust(left=0.10, right=0.96, bottom=0.11, top=0.96)


def fit_axes_to_figure(fig, axes, place, pad_px=6, iters=2):
    """Size the margins so every axis label, tick label and attached colorbar
    stays inside the canvas, whatever the canvas size.

    Fixed fractional margins (e.g. right=0.96) leave a constant *share* of the
    width for things whose size is constant in *pixels*: a colorbar and its
    label slide off a narrow canvas, and y-labels get cut. Instead, measure how
    far each axes' tight bbox (which includes inset/child axes such as an
    inset colorbar) overhangs its box, in pixels, and shrink the content
    rectangle by that much. `place(l, b, r, t)` positions `axes` inside that
    figure-fraction rectangle. Two passes, because overhangs depend slightly on
    the box (equal-aspect images, colorbars sized in axes units). ~5 ms; call
    it on resize, not on every draw.
    """
    try:
        W, H = float(fig.bbox.width), float(fig.bbox.height)
        if W < 60 or H < 60:
            return
        renderer = fig.canvas.get_renderer()
        l, b, r, t = 0.10, 0.11, 0.96, 0.96
        for _ in range(iters):
            place(l, b, r, t)
            # Bring ticks, labels and colorbars up to date for this size without
            # rasterising: measured before the canvas has drawn at a new size,
            # label extents come out ~20 px short and a label gets clipped.
            # It fires draw_event; _hc_layout_pass tells blit handlers it drew
            # nothing worth keeping.
            fig._hc_layout_pass = True
            try:
                fig.draw_without_rendering()
            finally:
                fig._hc_layout_pass = False
            ovl = ovr = ovb = ovt = 0.0
            for ax in axes:
                if ax is None or not ax.get_visible():
                    continue
                ax.apply_aspect()
                tb = ax.get_tightbbox(renderer)
                if tb is None:
                    continue
                box = ax.get_position(original=True).transformed(fig.transFigure)
                ovl = max(ovl, box.x0 - tb.x0)
                ovr = max(ovr, tb.x1 - box.x1)
                ovb = max(ovb, box.y0 - tb.y0)
                ovt = max(ovt, tb.y1 - box.y1)
            l = (ovl + pad_px) / W
            r = 1.0 - (ovr + pad_px) / W
            b = (ovb + pad_px) / H
            t = 1.0 - (ovt + pad_px) / H
            if r - l < 0.15 or t - b < 0.15:     # canvas too small to honour labels
                l, r = min(l, 0.4), max(r, 0.6)
                b, t = min(b, 0.4), max(t, 0.6)
        place(l, b, r, t)
    except Exception as e:
        print(f"fit_axes_to_figure: {type(e).__name__}: {e}")


# ── multi-extension FITS ingest ──────────────────────────────────────────────
# Structural / bookkeeping cards that must never be inherited from the primary
# header by an image extension (they describe the *primary* HDU, not this one).
_HDR_NOT_INHERITED = {
    'SIMPLE', 'XTENSION', 'BITPIX', 'NAXIS', 'EXTEND', 'PCOUNT', 'GCOUNT',
    'EXTNAME', 'EXTVER', 'EXTLEVEL', 'BSCALE', 'BZERO', 'BLANK', 'END',
    'CHECKSUM', 'DATASUM', 'INHERIT',
}

# Extension names that clearly hold something other than science flux. Used only
# to rank the pre-selection in the picker — the user can still choose them.
_ANCILLARY_EXTNAMES = ('ERR', 'ERROR', 'SIG', 'SIGMA', 'NOISE', 'VAR', 'VARIANCE',
                       'IVAR', 'WEIGHT', 'WHT', 'WMAP', 'DQ', 'MASK', 'FLAG',
                       'QUAL', 'EXP', 'CON', 'BKG', 'BACKGROUND')


def _hdr_get(header, key, default=None):
    """header.get() that tolerates a missing/odd header object."""
    try:
        return header.get(key, default)
    except Exception:
        return default


def _inherit_primary_cards(header, primary_header):
    """Return a copy of `header` with cards it lacks filled in from the primary.

    Multi-extension files routinely keep the observation metadata (OBJECT,
    REDSHIFT, and often the spectral WCS) in the primary HDU while the data sits
    in an image extension. Only *missing* keys are added, so anything the
    extension states itself always wins; structural cards are never copied.
    """
    if primary_header is None or header is None or primary_header is header:
        return header
    try:
        merged = header.copy()
        for card in primary_header.cards:
            key = card.keyword
            if not key or key in _HDR_NOT_INHERITED or key in ('COMMENT', 'HISTORY'):
                continue
            if key.startswith('NAXIS') or key.startswith('TFORM') or key.startswith('TTYPE'):
                continue
            if key not in merged:
                merged[key] = (card.value, card.comment)
        return merged
    except Exception as e:
        print(f'Could not inherit primary-header cards: {e}')
        return header


def _extension_kind(header, data):
    """Classify one HDU for ingest: 'bintable', '1d', 'cube', or None."""
    if data is None:
        return None
    if _hdr_get(header, 'XTENSION') == 'BINTABLE':
        return 'bintable'
    ndim = getattr(data, 'ndim', 0)
    if ndim == 1:
        return '1d'
    if ndim in (3, 4):
        return 'cube'
    return None


# ── Resolving power from the instrument's own headers ────────────────────────
#
# R is not a free parameter: it convolves the stellar templates to the
# instrument's line-spread function before pPXF fits a LOSVD, so an R that is
# wrong by a factor of two biases sigma_*. Almost no IFU cube states R outright,
# but every one of them states the configuration that determines it — grating,
# slicer, channel/band — so R is recovered from those. Everything derived here
# is a *nominal* instrument value, announced on the console and attributed in
# the R button's tooltip, and the user can always type over it.

# The instrument resolution tables and the LSF curves themselves live in
# HyperCube_LSF, which is Qt-free so the batch runner and the template layer can
# share them. These names stay as aliases: the resolving-power tiers below read
# them exactly as before, and there is still only one definition of each.
_KCWI_FWHM_LARGE    = HyperCube_LSF.KCWI_FWHM_LARGE
_KCWI_ANCHORED      = HyperCube_LSF.KCWI_ANCHORED
_KCWI_SLICER_GAIN   = HyperCube_LSF.KCWI_SLICER_GAIN
_KCWI_SLICER_LETTER = HyperCube_LSF.KCWI_SLICER_LETTER
_MIRI_MRS_R         = HyperCube_LSF.MIRI_MRS_R
_NIRSPEC_R          = HyperCube_LSF.NIRSPEC_R
_kcwi_grating_fwhm  = HyperCube_LSF.kcwi_grating_fwhm


def _kcwi_supercube_gratings(header):
    """Gratings a coadded KCWI supercube was built from, per its HISTORY.

    A supercube keeps none of the instrument keywords, but the combine step
    records what went into it ("Supercube created by combining: RH2, RH1, BH1,
    BLL"). That does not yield one R — the pieces have different resolutions —
    but it does say exactly which, which is what the user needs to choose.
    """
    try:
        history = [str(h) for h in header['HISTORY']]
    except (KeyError, TypeError):
        return []
    for line in history:
        if 'combining' not in line.lower():
            continue
        tokens = line.split(':', 1)[-1].replace(' and ', ',').split(',')
        found = []
        for t in tokens:
            hit = _kcwi_grating_fwhm(t)
            if hit and hit[0] not in [f[0] for f in found]:
                found.append(hit)
        if found:
            return found
    return []


def _muse_resolving_power(lam, model=HyperCube_LSF.MUSE_LSF_DEFAULT):
    """VLT/MUSE R at `lam` (Å) under the named LSF parameterisation.

    See HyperCube_LSF.MUSE_LSF_MODELS: the measured and the nominal curves
    disagree by ~9% at 4800 Å and cross near 6000 Å, so which one is in use is
    recorded in the provenance string rather than assumed.
    """
    R = HyperCube_LSF.muse_lsf(model).R(lam)
    return float(R) if np.isfinite(R) and R > 0 else None


def _header_str(header, key):
    """A header value as a stripped upper-case string, or '' if absent."""
    v = header.get(key)
    return str(v).strip().upper() if v is not None else ''


def resolving_power_from_header(header, wl=None):
    """Nominal resolving power for the configuration this header describes.

    Returns `(R, provenance)`, or `(None, reason)` when nothing in the header
    determines it. `wl` is the cube's wavelength axis, used to evaluate a
    wavelength-dependent R at mid-coverage and to tell a KCWI blue cube from a
    red one. Three tiers are tried in order: a keyword stating R outright, a
    keyword stating the resolution element, and the named instrument.
    """
    lam_mid = None
    if wl is not None and len(np.atleast_1d(wl)):
        w = np.asarray(wl, dtype=float)
        w = w[np.isfinite(w)]
        if w.size:
            lam_mid = float(np.median(w))

    # ── Tier 1: the header states R (or a resolution element) directly ──
    # Except for a KCWI/KCRM grating whose LSF has been MEASURED: the DRP's
    # SPECRES is 2.7-3.3x broader than the sky lines in those cubes (see
    # HyperCube_LSF.KCWI_FWHM_LARGE), so the measurement in tier 2 must win.
    skip_header_R = False
    if any(s in _header_str(header, 'INSTRUME') for s in ('KCWI', 'KCRM')):
        b_cw, r_cw = _safe_float(header.get('BCWAVE')), _safe_float(header.get('RCWAVE'))
        if lam_mid and np.isfinite(b_cw) and np.isfinite(r_cw):
            g_key = 'BGRATNAM' if abs(lam_mid - b_cw) <= abs(lam_mid - r_cw) else 'RGRATNAM'
        else:
            g_key = 'RGRATNAM' if np.isfinite(r_cw) else 'BGRATNAM'
        skip_header_R = _header_str(header, g_key) in _KCWI_ANCHORED
    for key in ('RESOLVINGP', 'RESOLVING_POWER', 'SPECRES', 'RESOLUTIO',
                'RESOLUTION', 'R'):
        if skip_header_R:
            break
        v = _safe_float(header.get(key))
        if not np.isfinite(v) or v <= 0:
            continue
        # SPECRES/RESOLUTION are written both ways round. A resolving power is
        # a large dimensionless number; a resolution element is a small width
        # in the spectral unit, so the magnitude disambiguates them.
        if v > 50:
            return v, f'header {key} = {v:g}'
        if lam_mid:
            return lam_mid / v, (f'header {key} = {v:g} read as a resolution '
                                 f'element at {lam_mid:.0f}')

    for key in ('RESOLWAV', 'FWHMSPEC', 'LSFWID'):
        v = _safe_float(header.get(key))
        if np.isfinite(v) and v > 0 and lam_mid:
            return lam_mid / v, f'header {key} = {v:g} (resolution element)'

    # ── Tier 2: the named instrument configuration ──
    instrument = _header_str(header, 'INSTRUME')

    if 'KCWI' in instrument or 'KCRM' in instrument:
        slicer = _header_str(header, 'IFUNAM') or 'LARGE'
        gain = _KCWI_SLICER_GAIN.get(slicer)
        # Which arm does this cube come from? Compare its coverage against the
        # two arms' central wavelengths rather than trusting that only one
        # grating is named -- a KCWI header names both, whichever arm it holds.
        blue, red = _safe_float(header.get('BCWAVE')), _safe_float(header.get('RCWAVE'))
        arm = None
        if lam_mid and np.isfinite(blue) and np.isfinite(red):
            arm = 'B' if abs(lam_mid - blue) <= abs(lam_mid - red) else 'R'
            if wl is not None and len(np.atleast_1d(wl)) > 1:
                w = np.asarray(wl, dtype=float)
                lo, hi = np.nanmin(w), np.nanmax(w)
                if lo < blue < hi and lo < red < hi:
                    print('Resolving power: this cube spans both KCWI arms — R '
                          'differs between them; using the arm nearest mid-coverage.')
        elif np.isfinite(blue):
            arm = 'B'
        elif np.isfinite(red):
            arm = 'R'
        # A KCWI header names BOTH gratings whichever arm the cube holds, so the
        # arm decided above is what picks the right one.
        grating = _header_str(header, 'BGRATNAM' if arm == 'B' else 'RGRATNAM')
        if not grating:
            grating = (_header_str(header, 'BGRATNAM')
                       or _header_str(header, 'RGRATNAM')
                       or _header_str(header, 'GRATNAM'))
        fwhm = _KCWI_FWHM_LARGE.get(grating)
        if fwhm and lam_mid:
            if not gain:
                gain, slicer = 1.0, 'LARGE (assumed)'
            R = lam_mid / (fwhm / gain)
            note = (f'{instrument} {grating} grating, {slicer.title()} slicer '
                    f'— {fwhm / gain:.2f} Å FWHM at {lam_mid:.0f} Å')
            if grating not in _KCWI_ANCHORED:
                note += ' (nominal, unconfirmed for this grating)'
            return R, note
        if not grating:
            # Coadds and supercubes drop the instrument keywords, but the
            # combine step records its ingredients. Those have different
            # resolutions, so report them rather than average them into a
            # single number that would be wrong everywhere.
            parts = _kcwi_supercube_gratings(header)
            if parts and lam_mid:
                shown = []
                for nm, fwhm_large, letter in parts:
                    # A token may name its own slicer ('BLL'); otherwise fall
                    # back to the header's, or Large. Quote the resolution
                    # element, not an R: R = lambda/FWHM, and each grating
                    # covers only its own part of the band, so an R quoted at
                    # the supercube's midpoint would be for a wavelength most
                    # of these gratings never saw.
                    g = _KCWI_SLICER_GAIN.get(_KCWI_SLICER_LETTER.get(letter),
                                              gain or 1.0)
                    shown.append(f'{nm} {fwhm_large / g:.2f} Å')
                detail = ', '.join(shown)
                print(f'Resolving power: this is a coadded supercube of '
                      f'{len(parts)} gratings with different resolutions '
                      f'({detail} FWHM). No single R describes it — set R = '
                      f'λ/FWHM for the grating covering the line you fit '
                      f'(e.g. {parts[0][1]:.2f} Å → R ≈ '
                      f'{6800 / parts[0][1]:.0f} at 6800 Å).')
                return None, (f'{instrument} supercube combining '
                              f'{", ".join(nm for nm, _, _ in parts)}')
            return None, (f'{instrument} cube carries no grating keywords '
                          f'(BGRATNAM/RGRATNAM) — and a cube spanning both arms '
                          f'has no single R in any case')

    if 'MIRI' in instrument:
        key = (_header_str(header, 'CHANNEL'), _header_str(header, 'BAND'))
        R = _MIRI_MRS_R.get(key)
        if R:
            return R, f'MIRI MRS channel {key[0]} band {key[1]} (band-averaged)'

    if 'NIRSPEC' in instrument:
        disperser = _header_str(header, 'GRATING') or _header_str(header, 'DISPERSER')
        R = _NIRSPEC_R.get(disperser)
        if R:
            return R, f'NIRSpec {disperser}'

    if instrument.startswith('IRS') or 'SPITZER' in _header_str(header, 'TELESCOP'):
        aper = _header_str(header, 'APERNAME')
        lam_um = lam_mid
        if lam_um and str(header.get('CUNIT3', '')).strip().lower() not in ('um', 'micron', 'microns'):
            lam_um = lam_um / 1e4 if lam_um > 1000 else lam_um
        R = HyperCube_LSF.spitzer_irs_R(aper, lam_um)
        if R:
            return R, (f'Spitzer IRS {aper} nominal R at {lam_um:.1f} um' if lam_um
                       else f'Spitzer IRS {aper} nominal R')

    if 'MUSE' in instrument and lam_mid:
        R = _muse_resolving_power(lam_mid)
        if R:
            return R, (f'{HyperCube_LSF.muse_lsf().label} '
                       f'evaluated at {lam_mid:.0f} A')

    return None, (f'no resolving power in the header for instrument '
                  f'{instrument or "(unnamed)"}')


def loadable_extensions(hdul):
    """List the HDUs of an open HDUList that HyperCube knows how to ingest.

    Returns dicts in file order: {'ext', 'name', 'kind', 'shape', 'bunit',
    'has_wcs3', 'ncols', 'rank'} — `kind` as per `_extension_kind`, `has_wcs3`
    True when the extension itself carries a spectral WCS, and `rank` a sort key
    (lower = better default) used to pre-select the most likely science array.
    """
    out = []
    # Coordinate tables a -TAB axis points at (Spitzer IRS 'WCS-TAB') are
    # part of the cube's WCS, not data to offer in the picker.
    wcs_tables = set()
    for hdu in hdul:
        for i in (1, 2, 3):
            v = str(_hdr_get(hdu.header, f'PS{i}_0', '') or '').strip().upper()
            if v:
                wcs_tables.add(v)
    for ext, hdu in enumerate(hdul):
        header = hdu.header
        if ext and str(hdu.name or '').strip().upper() in wcs_tables:
            continue
        try:
            data = hdu.data
        except Exception as e:
            print(f'Extension {ext}: unreadable ({e}) — skipped.')
            continue
        kind = _extension_kind(header, data)
        if kind is None:
            continue
        name = str(hdu.name or '') or ('PRIMARY' if ext == 0 else f'EXT{ext}')
        if name.upper() == 'ASDF':
            continue  # JWST's serialized metadata tree, never science data
        has_wcs3 = ('CTYPE3' in header and 'CRVAL3' in header)
        upper = name.upper()
        ancillary = any(tok in upper.split('_') or upper.startswith(tok)
                        for tok in _ANCILLARY_EXTNAMES)
        # Prefer a spectral cube, then a cube without its own WCS, then a 1D
        # spectrum or table; demote anything whose name says it is not flux.
        base = {'cube': 0, '1d': 2, 'bintable': 3}[kind]
        if kind == 'cube' and not has_wcs3:
            base = 1
        out.append({
            'ext': ext,
            'name': name,
            'kind': kind,
            'shape': tuple(int(v) for v in getattr(data, 'shape', ()) or ()),
            'bunit': _hdr_get(header, 'BUNIT', '') or '',
            'has_wcs3': has_wcs3,
            'ncols': int(_hdr_get(header, 'TFIELDS', 0) or 0),
            'rank': (1 if ancillary else 0, base, ext),
        })
    return out


def _extension_type_label(cand):
    """Human-readable data type for one candidate extension."""
    if cand['kind'] == 'bintable':
        return f"Table ({cand['ncols']} columns)"
    if cand['kind'] == '1d':
        return '1D spectrum'
    nd = len(cand['shape'])
    return f'{nd}D cube' + ('' if cand['has_wcs3'] else ' (no spectral WCS)')


class SpaxelButton(QPushButton):
    def __init__(self, text, col, *args, **kwargs):
        super().__init__(text, *args, **kwargs)
        self.col = col

class _FitDockPanel(QFrame):
    """Right-column bottom pane hosting FitParamsWindow in L-split studio geometry.

    Exposes a `visibilityChanged` signal matching QDockWidget so all visibility
    listeners in ViewerWindow and tests stay identical.
    """
    visibilityChanged = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("FitParamsDock")
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(0)

    def setWidget(self, w):
        self._layout.addWidget(w)

    def setVisible(self, visible):
        was = self.isVisible()
        super().setVisible(visible)
        if bool(visible) != was:
            self.visibilityChanged.emit(bool(visible))


class _FastToolTip(QObject):
    """Show a widget's tooltip ~0.15 s after the pointer enters it, instead of
    Qt's ~0.7 s wake-up delay (the line-name buttons carry the line's identity
    and constraints there, and are read while scanning down a region)."""
    DELAY_MS = 150

    def __init__(self, widget):
        super().__init__(widget)
        self._w = widget
        self._t = QTimer(self)
        self._t.setSingleShot(True)
        self._t.timeout.connect(self._show)

    @classmethod
    def install(cls, widget):
        if getattr(widget, '_fast_tip', None) is None:
            widget._fast_tip = cls(widget)
            widget.installEventFilter(widget._fast_tip)

    def _show(self):
        w = self._w
        try:
            if w.underMouse() and w.toolTip():
                QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), w.toolTip(), w)
        except RuntimeError:
            pass

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t == QEvent.Enter:
            self._t.start(self.DELAY_MS)
        elif t in (QEvent.Leave, QEvent.MouseButtonPress, QEvent.Hide):
            self._t.stop()
            QtWidgets.QToolTip.hideText()
        return False


class FrameButton(QPushButton):
    rightClicked = pyqtSignal()

    def __init__(self, text, row, col, frame_id, feature, cell_role=None, *args, **kwargs):
        super().__init__(text, *args, **kwargs)
        self.row = row
        self.col = col
        self.frame_id = frame_id
        self.feature = feature
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding,
            QtWidgets.QSizePolicy.Fixed
        )
        if cell_role:
            self.set_cell_role(cell_role)

    def set_cell_role(self, role):
        self.setProperty("cellRole", role)
        if role in ("input", "inputBounded"):
            self.setCursor(Qt.IBeamCursor)
        elif role == "map":
            self.setCursor(Qt.PointingHandCursor)
        else:
            self.setCursor(Qt.ArrowCursor)
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event):
        if event.button() == Qt.RightButton:
            self.rightClicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        return QSize(0, hint.height())


_TREE_BRANCH_QSS = None


def _tree_branch_qss():
    """Stylesheet giving QTreeView legible ▸ / ▾ branch arrows.

    Under the dark theme Qt's default arrows are near-black on near-black. A
    stylesheet can only use image files for them, so draw two small arrows once
    into the Sky Layers cache folder and point the stylesheet at them."""
    global _TREE_BRANCH_QSS
    if _TREE_BRANCH_QSS is not None:
        return _TREE_BRANCH_QSS
    try:
        folder = hcsky.cache_dir() / 'ui'
        folder.mkdir(parents=True, exist_ok=True)
        paths = {}
        for name, pts in (('closed', [(4, 2), (11, 7), (4, 12)]),
                          ('open', [(2, 4), (12, 4), (7, 11)])):
            pm = QPixmap(14, 14)
            pm.fill(Qt.transparent)
            qp = QtGui.QPainter(pm)
            qp.setRenderHint(QtGui.QPainter.Antialiasing)
            qp.setPen(Qt.NoPen)
            qp.setBrush(QtGui.QColor('#f0a030'))   # the theme's orange: legible on dark and light
            qp.drawPolygon(QtGui.QPolygon([QPoint(x, y) for x, y in pts]))
            qp.end()
            path = folder / f'branch_{name}.png'
            pm.save(str(path))
            paths[name] = path.as_posix()
        _TREE_BRANCH_QSS = (
            "QTreeView::branch:has-children:!has-siblings:closed,"
            "QTreeView::branch:closed:has-children:has-siblings"
            f" {{ border-image: none; image: url({paths['closed']}); }}"
            "QTreeView::branch:open:has-children:!has-siblings,"
            "QTreeView::branch:open:has-children:has-siblings"
            f" {{ border-image: none; image: url({paths['open']}); }}")
    except Exception as e:
        print(f'Tree arrows: {type(e).__name__}: {e}')
        _TREE_BRANCH_QSS = ''
    return _TREE_BRANCH_QSS


class _SortItem(QtWidgets.QTreeWidgetItem):
    """Tree row sorted by the real values in Qt.UserRole (wavelength, arcsec, MB…),
    not their text. Unknown values (stored as inf) sort last in either direction."""

    def __lt__(self, other):
        tw = self.treeWidget()
        col = tw.sortColumn() if tw else 0
        a, b = self.data(col, Qt.UserRole), other.data(col, Qt.UserRole)
        if a is None or b is None:
            return super().__lt__(other)
        desc = tw is not None and tw.header().sortIndicatorOrder() == Qt.DescendingOrder
        a_miss = isinstance(a, float) and not np.isfinite(a)
        b_miss = isinstance(b, float) and not np.isfinite(b)
        if a_miss != b_miss:
            return a_miss if desc else b_miss
        return a < b


class _DragGrip(QLabel):
    """Handle that drags a Sky Layers row to a new place in the stack."""

    def __init__(self, viewer, layer_id):
        super().__init__('⠿')
        self._viewer, self._id, self._line = viewer, layer_id, None
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip('Drag to reorder')
        self.setStyleSheet('color:#94a3b8;')

    def _gap(self, event):
        """(gap index, y of that gap) under the cursor, in the list of rows."""
        lay = self._viewer._sky_rows_layout
        rows = [lay.itemAt(i).widget() for i in range(lay.count()) if lay.itemAt(i).widget() is not None]
        y = lay.parentWidget().mapFromGlobal(event.globalPos()).y()
        gap = sum(y > r.geometry().center().y() for r in rows)
        return gap, (rows[gap].y() - 2 if gap < len(rows) else rows[-1].geometry().bottom() + 1)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        host = self._viewer._sky_rows_layout.parentWidget()
        self._line = QFrame(host)                  # shows where the row will land
        self._line.setStyleSheet('background:#ffb347;')
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self._line is None:
            return
        host = self._line.parentWidget()
        _gap, y = self._gap(event)
        self._line.setGeometry(0, max(0, y), host.width(), 3)
        self._line.show()
        self._line.raise_()
        scroll = host.parentWidget().parentWidget()      # host → viewport → scroll area
        scroll.ensureVisible(0, host.mapFromGlobal(event.globalPos()).y(), 0, ui_px(20))

    def mouseReleaseEvent(self, event):
        if self._line is None:
            return
        moved = self._line.isVisible()
        self._line.deleteLater()
        self._line = None
        self.setCursor(Qt.OpenHandCursor)
        if moved:
            self._viewer.sky.move_to(self._id, self._gap(event)[0])
            self._viewer._render_sky_layers()
            self._viewer._sky_refresh_rows()


def install_error_handler(viewer):
    """Keep HyperCube running after an unexpected error in a click or menu action.

    Without a custom sys.excepthook, PyQt5 aborts the whole program. Each distinct
    error is shown once (an error in a hover would otherwise reopen the message on
    every mouse move); every one is printed to the terminal."""
    import traceback
    seen = set()

    def hook(kind, err, tb):
        traceback.print_exception(kind, err, tb)
        if not issubclass(kind, Exception):              # Ctrl-C and friends
            return
        app = QApplication.instance()
        last = traceback.extract_tb(tb)[-1:] if tb else []
        key = (kind, last[0].filename, last[0].lineno) if last else (kind, str(err))
        if key in seen or app is None or QThread.currentThread() is not app.thread():
            return
        seen.add(key)
        box = QMessageBox(QMessageBox.Warning, 'Something went wrong',
                          'That action failed, but HyperCube is still running.\n\n'
                          'It is a good idea to save your session now, under a new name.',
                          QMessageBox.Close, viewer)
        box.setInformativeText(f'{kind.__name__}: {str(err)[:300]}')
        box.setDetailedText(''.join(traceback.format_exception(kind, err, tb)))
        save = box.addButton('Save Session…', QMessageBox.AcceptRole)
        box.setModal(False)
        box.setAttribute(Qt.WA_DeleteOnClose)
        box.buttonClicked.connect(lambda b: viewer.save_session() if b is save else None)
        box.show()
    sys.excepthook = hook


class SourceCoordsBox(QWidget):
    """Target RA/Dec for the source dialogs: filled from the header, editable.

    The best header position is filled in automatically (see
    `HyperCube_Coords.header_candidates`); when HyperCube is not sure it is
    the target (no target keyword, or target keywords disagree) the line under
    the boxes says so in amber. "Header field…" lets the user choose any
    other position the header states, or any two keywords. The boxes accept
    decimal degrees or sexagesimal (RA in hours). The values persist on the
    viewer for the current cube, so reopening the dialog keeps a choice.
    """

    _AMBER = '#d08c1a'

    def __init__(self, viewer, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        self.ra_edit = QLineEdit()
        self.ra_edit.setPlaceholderText('deg or hh:mm:ss.s')
        self.dec_edit = QLineEdit()
        self.dec_edit.setPlaceholderText('deg or ±dd:mm:ss')
        self.pick_btn = QPushButton('Header field…')
        self.pick_btn.setToolTip('Choose which header keywords give the target position')
        dec_row = QHBoxLayout()
        dec_row.setContentsMargins(0, 0, 0, 0)
        dec_row.addWidget(self.dec_edit, 1)
        dec_row.addWidget(self.pick_btn)
        form.addRow('RA:', self.ra_edit)
        form.addRow('Dec:', dec_row)
        self.origin = QLabel('')
        self.origin.setWordWrap(True)
        self.origin.setStyleSheet('font-size: 11px; color: gray;')
        form.addRow(self.origin)
        self.ra_edit.textEdited.connect(self._typed)
        self.dec_edit.textEdited.connect(self._typed)
        self.pick_btn.clicked.connect(self._pick)
        self._populate()

    # ── state ────────────────────────────────────────────────────────────────
    def _header(self):
        return FITS_HEADER

    def _shape(self):
        return getattr(FITS_DATA, 'shape', None) if FITS_DATA is not None else None

    def _remember(self, origin, warn=False):
        self.viewer._source_coords = {'ra': self.ra_edit.text(), 'dec': self.dec_edit.text(),
                                      'origin': origin, 'warn': warn,
                                      'path': getattr(self.viewer, 'fits_path', None)}

    def _show_origin(self, text, warn=False):
        self.origin.setText(text)
        self.origin.setStyleSheet(f'font-size: 11px; color: {self._AMBER if warn else "gray"};')

    def _set(self, ra, dec):
        self.ra_edit.setText(f'{ra:.6f}')
        self.dec_edit.setText(f'{dec:+.6f}')

    @staticmethod
    def _describe(c):
        keys = f"{c['ra_key']}/{c['dec_key']}" if c['ra_key'] else c['desc']
        try:
            sra, sdec = hcoord.format_sexagesimal(c['ra'], c['dec'])
            pos = f'{sra} {sdec}'
        except Exception:
            pos = ''
        return keys, pos

    def _populate(self):
        saved = getattr(self.viewer, '_source_coords', None)
        if saved and saved.get('path') == getattr(self.viewer, 'fits_path', None):
            self.ra_edit.setText(saved.get('ra', ''))
            self.dec_edit.setText(saved.get('dec', ''))
            self._show_origin(saved.get('origin', ''), saved.get('warn', False))
            return
        cands = hcoord.header_candidates(self._header(), self._shape())
        best, sure, note = hcoord.choose(cands)
        if best is None:
            self._show_origin(note, warn=True)
            return
        self._set(best['ra'], best['dec'])
        keys, pos = self._describe(best)
        text = f'From {keys} ({best["desc"]}) = {pos}' if sure else note
        self._show_origin(text, warn=not sure)
        self._remember(text, warn=not sure)

    def _typed(self, *_):
        self._show_origin('Typed by hand.')
        self._remember('Typed by hand.')

    def coords(self):
        """(ra_deg, dec_deg) from the boxes; raises ValueError with a reason."""
        ra = hcoord.parse_ra(self.ra_edit.text())
        dec = hcoord.parse_dec(self.dec_edit.text())
        if ra is None or dec is None:
            raise ValueError('Enter RA and Dec (degrees, or sexagesimal with RA in hours), '
                             'or choose a header field.')
        return ra, dec

    # ── picker ───────────────────────────────────────────────────────────────
    def _pick(self):
        header = self._header()
        if header is None:
            QMessageBox.information(self, 'Header field', 'Open a cube first.')
            return
        cands = hcoord.header_candidates(header, self._shape())
        try:
            cur = self.coords()
        except ValueError:
            cur = None
        dlg = QDialog(self)
        dlg.setWindowTitle('Target position from the header')
        dlg.setMinimumWidth(ui_px(620))
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel('Positions this header states (best first):'))
        lst = QtWidgets.QListWidget()
        for c in cands:
            keys, pos = self._describe(c)
            sep = (f' · {hcoord.separation_arcsec(cur[0], cur[1], c["ra"], c["dec"]):.0f}" from current'
                   if cur else '')
            item = QtWidgets.QListWidgetItem(
                f'{keys}  —  {c["desc"]}\n    {c["ra"]:.6f}, {c["dec"]:+.6f}   ({pos}){sep}'
                + (f'\n    {c["comment"]}' if c['comment'] else ''))
            lst.addItem(item)
        if cands:
            lst.setCurrentRow(0)
        lay.addWidget(lst, 1)

        # Any two keywords, for headers whose dialect is not recognised.
        keys = [k for k in header.keys() if k and k not in ('COMMENT', 'HISTORY')]
        keys = list(dict.fromkeys(keys))
        custom = QGroupBox('Or use any two keywords')
        custom.setCheckable(True)
        custom.setChecked(not cands)
        cl = QFormLayout(custom)
        ra_key = QComboBox(); ra_key.setEditable(True); ra_key.addItems(keys)
        dec_key = QComboBox(); dec_key.setEditable(True); dec_key.addItems(keys)
        for combo, guess in ((ra_key, ('RA', 'OBJRA', 'TARGRA')), (dec_key, ('DEC', 'OBJDEC', 'TARGDEC'))):
            for g in guess:
                if g in keys:
                    combo.setCurrentText(g)
                    break
        preview = QLabel('')
        cl.addRow('RA keyword:', ra_key)
        cl.addRow('Dec keyword:', dec_key)
        cl.addRow(preview)
        lay.addWidget(custom)

        def _custom_pair():
            return hcoord.pair_from_keys(header, ra_key.currentText().strip(),
                                         dec_key.currentText().strip())

        def _update_preview(*_):
            c = _custom_pair()
            if c is None:
                preview.setText(f'{ra_key.currentText()} = {header.get(ra_key.currentText(), "—")!s},  '
                                f'{dec_key.currentText()} = {header.get(dec_key.currentText(), "—")!s}'
                                '  → not a valid RA/Dec')
            else:
                _, pos = self._describe(c)
                preview.setText(f'→ {c["ra"]:.6f}, {c["dec"]:+.6f}   ({pos})')
        ra_key.currentTextChanged.connect(_update_preview)
        dec_key.currentTextChanged.connect(_update_preview)
        _update_preview()
        lst.itemClicked.connect(lambda *_: custom.setChecked(False))

        row = QHBoxLayout()
        ok = QPushButton('Use'); ok.setDefault(True)
        cancel = QPushButton('Cancel')
        row.addStretch(); row.addWidget(ok); row.addWidget(cancel)
        lay.addLayout(row)
        cancel.clicked.connect(dlg.reject)

        def _accept():
            if custom.isChecked():
                c = _custom_pair()
                if c is None:
                    preview.setText(preview.text() + '  — choose two keywords that parse.')
                    return
                c['desc'] = 'chosen keywords'
            else:
                i = lst.currentRow()
                if i < 0 or i >= len(cands):
                    return
                c = cands[i]
            self._set(c['ra'], c['dec'])
            k, pos = self._describe(c)
            text = f'From {k} ({c["desc"]}) = {pos} — chosen by you.'
            self._show_origin(text)
            self._remember(text)
            dlg.accept()
        ok.clicked.connect(_accept)
        lst.itemDoubleClicked.connect(lambda *_: _accept())
        dlg.exec_()


def resolve_coords_with_ned(box, status, dialog, apply_fn, no_z_fn=None):
    """Shared 'Resolve coordinates (NED)' handler for both source dialogs.

    Queries NED within 0.5' of the box's RA/Dec and takes the NEAREST object
    WITH a redshift (the old code took NED's first row, which could be a star
    with none). When the nearest object is a sub-object without one (an H II
    region 'NGC 3938:[HK83] 116'), its HOST galaxy's redshift is used; only
    then does the search widen to 2'. Separations are always reported.
    """
    try:
        ra, dec = box.coords()
    except ValueError as e:
        status.setText(str(e))
        return

    def _say(text):
        status.setText(text)
        dialog.repaint()
        QApplication.processEvents()

    _say(f'Querying NED within 0.5\u2032 of RA={ra:.5f}, Dec={dec:+.5f}\u2026')
    try:
        rows = hcoord.ned_region(ra, dec, radius_arcmin=0.5)
    except Exception as e:
        status.setText(f'NED query failed: {e}')
        return
    hit, nearest = hcoord.nearest_with_redshift(rows)
    note = ''
    # The target itself may be a catalogued sub-object of a galaxy: take the
    # host's redshift rather than whatever other galaxy lies within 2'.
    if nearest is not None and nearest.get('z') is None and nearest['sep_arcsec'] < 5:
        host = hcoord.host_name(nearest['name'])
        if host:
            _say(f'{nearest["name"]} ({nearest["sep_arcsec"]:.1f}\") has no redshift - '
                 f'looking up its host {host}\u2026')
            try:
                hname, hz = hcoord.ned_object_redshift(host)
            except Exception:
                hname, hz = host, None
            if hz is not None:
                apply_fn(nearest['name'], hz)   # label (if blank) = the target, z = host's
                status.setText(f'\u2713  z = {hz:.6f}  from host {hname}.  Target matches '
                               f'{nearest["name"]} ({nearest["sep_arcsec"]:.1f}\" away), '
                               f'which has no redshift of its own.')
                return
    if hit is None:
        _say('Nothing with a redshift within 0.5\u2032 - widening to 2\u2032\u2026')
        try:
            rows2 = hcoord.ned_region(ra, dec, radius_arcmin=2.0)
            hit, _ = hcoord.nearest_with_redshift(rows2)
            note = ' (widened to 2\u2032)'
        except Exception as e:
            note = f' (2\u2032 search failed: {e})'
    if hit is None:
        if nearest is not None:
            status.setText(f'NED: nearest object {nearest["name"]} ({nearest["sep_arcsec"]:.1f}\") '
                           f'has no redshift, and nothing nearby does{note}. Enter z by hand.')
            if no_z_fn is not None:
                no_z_fn(nearest['name'])
        else:
            status.setText(f'NED: no object near these coordinates{note}. Check RA/Dec.')
        return
    apply_fn(hit['name'], hit['z'])
    extra = ''
    if nearest is not None and nearest['name'] != hit['name']:
        extra = f'  Nearer: {nearest["name"]} ({nearest["sep_arcsec"]:.1f}\", no z).'
    status.setText(f'\u2713  z = {hit["z"]:.6f}   (NED matched: {hit["name"]}, '
                   f'{hit["sep_arcsec"]:.1f}\" away{note}).{extra}')


class _GuiInvoker(QObject):
    """Runs a callable on the GUI thread for a worker thread and hands back its
    value: the MCP server's request threads must not touch Qt directly."""
    _run = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._run.connect(self._do, Qt.QueuedConnection)

    @staticmethod
    def _do(job):
        try:
            job['value'] = job['fn']()
        except BaseException as e:            # re-raised in the calling thread
            job['error'] = e
        job['event'].set()

    def __call__(self, fn, timeout=60.0):
        import threading
        app = QApplication.instance()
        if app is None or QThread.currentThread() is app.thread():
            return fn()                        # already on the GUI thread
        job = {'fn': fn, 'event': threading.Event()}
        self._run.emit(job)
        if not job['event'].wait(timeout):
            raise hcagent.ToolError(f'HyperCube did not answer within {timeout:.0f} s '
                                    '(a dialog may be waiting for the user).')
        if 'error' in job:
            raise job['error']
        return job.get('value')


class _Relay(QObject):
    """Carries results from plain worker threads (a ThreadPoolExecutor) back to
    the GUI thread: emitting from any thread queues the call to the receiver."""
    got = pyqtSignal(object)


class _BackgroundTask(QThread):
    """Run one plain function off the GUI thread (network fetches, searches).

    The function must not touch Qt; its return value or error comes back on the
    GUI thread through `done` / `failed`. A task cannot interrupt a blocking
    HTTP call, so "cancel" means the caller ignores the result."""
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self._fn = fn

    def run(self):
        try:
            self.done.emit(self._fn())
        except Exception as e:
            self.failed.emit(f'{type(e).__name__}: {e}')


class ViewerWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.fit_params_window = None  # Placeholder, initially None
        self.fit_params_dock = None   # QDockWidget wrapper, initially None
        self.fits_header = None
        self.fits_data = None
        self.is_1d_spectrum = False
        self.current_spaxel = None  # Stores the currently highlighted spaxel (x, y)
        # Gaussian component line actors (populated during interactive 'g' draws;
        # must exist up front so update_buttons can .clear() it after a CSV fit load)
        self.gaussian_component_lines = []
        self.locked = False  # Initially unlocked
        self._chanmap_active = False   # True while C is held
        # Brightness/contrast drag state
        self._bc_drag_active = False
        # Sky Layers (HyperCube_Sky): imaging/catalog layers under and over the
        # cube, plus the cube's own place and opacity in that stack.
        self.sky = hcsky.LayerStack()
        self._sky_artists = []     # artists drawn for sky layers (cleared on re-render)
        self._cube_artist = None   # the cube image's AxesImage (set by draw_image)
        self._init_guess_spaxel = None   # (x, y) that has interactive init guesses
        self._blue_rect = None            # blue rectangle marking that spaxel
        self._edit_spaxel = None          # (x, y) in single-spaxel edit mode, else None
        self._edit_orig_fit_rows = None   # this spaxel's fit rows before Clear (for revert)
        self._edit_prev_override = None   # this spaxel's override before Clear (for revert)
        self._edited_overlay_on = False   # show translucent boxes on edited spaxels
        self._edited_overlay_patches = [] # the overlay Rectangle artists
        self._prior_overlay_on = False    # green shading where the CiK prior acted
        self._prior_overlay_artist = None
        self._bc_drag_start  = None   # (x, y) in axes data coords at press
        self._bc_vmin0 = None         # vmin at drag start
        self._bc_vmax0 = None         # vmax at drag start
        self._chanmap_start  = None    # wavelength where C was pressed
        self._chanmap_span   = None    # axvspan patch on spectrum_ax
        self._chanmap_locked = False   # True after C released (selection fixed)
        self._chanmap_handle_left  = None   # ◀ annotation on left  edge of span
        self._chanmap_handle_right = None   # ▶ annotation on right edge of span
        self._chanmap_drag_active  = False  # True while user is dragging the span
        self._chanmap_drag_x_start = None   # xdata at drag-press
        self._chanmap_drag_wav_start = None # (wav0, wav1) at drag-press
        # Subtraction windows (X and V keys)
        self._submap = {'x': {'active': False, 'start': None, 'span': None, 'locked': False},
                        'v': {'active': False, 'start': None, 'span': None, 'locked': False}}
        self.spectrum_cursor_pos = None  # Add tracking for spectrum cursor position
        self.spectrum_ax = None
        self.drawing_line = None
        # Spline continuum drawing state ('S' key connect-the-dots)
        self._spline_drawing = False
        self._spline_knots = []          # list of (x, y) placed knots
        self._spline_dot_artist = None   # markers at the knots
        self._spline_poly_artist = None  # connect-the-dots / spline preview curve
        self._spline_rubber_artist = None  # live segment from last knot to cursor
        # Polynomial continuum drawing state ('P' key two-click range)
        self._poly_drawing = False
        self._poly_x1 = None             # range start (first 'P' press)
        self._poly_preview_artist = None  # live fitted-polynomial preview curve
        self._poly_edge_artists = []     # vertical markers at the range edges
        self._poly_default_degree = 3    # default Chebyshev degree
        # On-spectrum instructional hint shown during interactive drawing
        self._spectrum_hint_artist = None
        self.fluxscalefactor = 1 # Default flux scale factor
        self.WLscalefactor = 1 # Default wavelength scale factor
        self.slope = 0  # Default slope
        self.intercept = 0  # Default intercept
        self.gaussian_active = False  # Toggle for Gaussian fitting
        self.current_gaussian = None  # Store the Gaussian plot
        self.initial_x = None  # Stores initial cursor position for Gaussian
        self.current_sigma = 10  # Default sigma
        self.current_amplitude = 1  # Default amplitude
        self.line_region = None
        
        self.zoom_rect = None  # Store the rectangle
        self.zoom_start_x = None  # Start position for zoom
        self.zoom_active = False
        self.zoom_limits = None  # Store zoom limits globally
        self.zoom_pad = 0.2
        self.modelfit = None
        
        self.initUI()

    def initUI(self):
        self.setWindowTitle("HyperCube")
        self.setGeometry(100, 100, 1400, 800)

        # ── Shared style helpers ────────────────────────────────────────
        _combo_qss = (
            "QComboBox { color: #eff0f1; background-color: #3c3f41; border: 1px solid #555; padding: 0 4px; }"
            "QComboBox::drop-down { border: none; }"
            "QComboBox QAbstractItemView {"
            "    color: #eff0f1; background-color: #3c3f41;"
            "    selection-background-color: #d7801a; selection-color: #000000;"
            "    border: 1px solid #555;}"
        )
        def _vsep():
            s = QFrame(self); s.setFrameShape(QFrame.VLine); s.setFrameShadow(QFrame.Sunken)
            return s
        def _tbtn(label, tip, size=28):
            b = QPushButton(label, self)
            b.setFixedSize(ui_px(size), ui_px(size)); b.setToolTip(tip)
            return b

        # ── Hidden state-holder controls (driven by View / Cube menus & right-click) ──
        # Kept as attributes on ViewerWindow so session save/restore, draw_image,
        # and reset_view work identically with zero top-toolbar visual footprint.
        self.open_fits_button = QPushButton("Open FITS", self)
        self.open_fits_button.clicked.connect(self.open_fits_file)
        self.open_fits_button.hide()

        self._cube_zoom_level = 1.0
        self._zoom_levels = [1/32, 1/16, 1/8, 1/4, 1/2, 1, 2, 4, 8, 16, 32]

        self.zoom_out_btn = _tbtn("−", "Zoom out", 24)
        self.zoom_out_btn.clicked.connect(self._cube_zoom_out)
        self.zoom_out_btn.hide()

        self.zoom_combo = QComboBox(self)
        self.zoom_combo.addItems([
            "Fit window", "Fit width", "Fit height",
            "3.125%", "6.25%", "12.5%", "25%", "50%",
            "100%", "200%", "400%", "800%", "1600%", "3200%"
        ])
        self.zoom_combo.setCurrentText("100%")
        self.zoom_combo.currentTextChanged.connect(lambda t: [self._cube_zoom_combo_changed(t), self.setFocus()])
        self.zoom_combo.hide()

        self.zoom_in_btn = _tbtn("+", "Zoom in", 24)
        self.zoom_in_btn.clicked.connect(self._cube_zoom_in)
        self.zoom_in_btn.hide()

        self.stretch_combo = QComboBox(self)
        self.stretch_combo.addItems(["minmax", "99.9%", "99.5%", "99%", "98%", "95%", "zscale", "manual"])
        self.stretch_combo.setCurrentText("99%")
        self.stretch_combo.currentTextChanged.connect(lambda _: [self._cube_redraw_with_current_settings(), self.setFocus()])
        self.stretch_combo.hide()

        self.scale_combo = QComboBox(self)
        self.scale_combo.addItems(["Linear", "Log", "Square root", "Squared", "Asinh"])
        self.scale_combo.setCurrentText("Linear")
        self.scale_combo.currentTextChanged.connect(lambda _: [self._cube_redraw_with_current_settings(), self.setFocus()])
        self.scale_combo.hide()

        self.cube_cmap_combo = QComboBox(self)
        self.cube_cmap_combo.addItems(['gray','gray_r','viridis','plasma','inferno','magma','hot','cool','Blues','Reds','Greens','bwr','seismic'])
        self.cube_cmap_combo.setCurrentText('gray')
        self.cube_cmap_combo.currentTextChanged.connect(
            lambda cmap: [setattr(self, '_last_cmap', cmap), self._cube_redraw_with_current_settings(), self.setFocus()]
        )
        self.cube_cmap_combo.hide()

        self.reset_view_btn = QPushButton("Reset", self)
        self.reset_view_btn.clicked.connect(self._cube_reset_view)
        self.reset_view_btn.hide()

        self._cube_rotation = 0
        self._show_snr_contour = False
        self._snr_contour = None
        self._cube_flip_h = False
        self._cube_flip_v = False
        self._cube_coords_mode = "xy"
        self.snr_contour_toggle = None
        self._xform_buttons = []
        self._xform_actions = []
        self._data_loaded = False

        self.bkg_image_btn = QPushButton("🌌 Bkg", self)
        self.bkg_image_btn.setEnabled(False)
        self.bkg_image_btn.clicked.connect(self._show_bkg_image_dialog)
        self.bkg_image_btn.hide()

        self._cube_opacity_lbl = QLabel("α:", self)
        self._cube_opacity_lbl.hide()

        self.cube_opacity_slider = QtWidgets.QSlider(Qt.Horizontal, self)
        self.cube_opacity_slider.setRange(0, 100)
        self.cube_opacity_slider.setValue(100)
        self.cube_opacity_slider.valueChanged.connect(self._cube_opacity_changed)
        self.cube_opacity_slider.hide()

        self._show_residuals = True
        self._spec_err_band = None
        self._resid_err_band = None
        self.resid_ax = None
        self.resid_line = None

        # ── Main L-Split Studio Layout ───────────────────────────────────
        # Left column: Full-height 2D Cube / Parameter Map + Map Switcher HUD
        # Right column: Vertical splitter (Top = Spectrum + Residuals, Bottom = Fit Panel)
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        self.splitter = QSplitter(Qt.Horizontal)

        # ── Left panel: Cube HUD + Full-Height Cube Canvas ───────────────
        self.left_panel = QWidget(self)
        self.left_layout = QVBoxLayout(self.left_panel)
        self.left_layout.setContentsMargins(0, 0, 0, 0)
        self.left_layout.setSpacing(0)
        self.left_panel.setMinimumWidth(ui_px(180))

        self.cube_hud_bar = QFrame(self.left_panel)
        self.cube_hud_bar.setObjectName("canvas_hud")
        self.cube_hud_bar.setFixedHeight(ui_px(28))
        cube_hud = QHBoxLayout(self.cube_hud_bar)
        cube_hud.setContentsMargins(8, 2, 8, 2)
        cube_hud.setSpacing(5)

        self.map_switcher_btn = QPushButton("Map: White Light ▾", self.cube_hud_bar)
        self.map_switcher_btn.setProperty("cellRole", "hud")
        self.map_switcher_btn.setFixedHeight(ui_px(22))
        self.map_switcher_btn.setToolTip("Switch displayed 2D map (White Light, Quality, Line Velocity / σ / Flux)")
        self.map_switcher_btn.clicked.connect(self._show_map_switcher_menu)
        cube_hud.addWidget(self.map_switcher_btn)

        self.map_reset_btn = QPushButton("✕", self.cube_hud_bar)
        self.map_reset_btn.setProperty("cellRole", "hud")
        self.map_reset_btn.setFixedSize(ui_px(22), ui_px(22))
        self.map_reset_btn.setToolTip("Return to White-Light cube image")
        self.map_reset_btn.clicked.connect(self._show_white_light_image)
        self.map_reset_btn.hide()
        cube_hud.addWidget(self.map_reset_btn)

        cube_hud.addStretch()

        self.selfsky_badge_lbl = QLabel("Self-Sky", self.cube_hud_bar)
        self.selfsky_badge_lbl.setStyleSheet(
            f"color: #fbbf24; background: #362815; border: 1px solid #d97706;"
            f" border-radius: 3px; padding: 1px 6px; {ui_font_css('small')}")
        self.selfsky_badge_lbl.setToolTip("Self-sky subtraction is active on this cube")
        self.selfsky_badge_lbl.hide()
        cube_hud.addWidget(self.selfsky_badge_lbl)

        # Zoom out / in (the S/N gate contour toggle lives in View now).
        for _sym, _tip, _fn in (("−", "Zoom out", self._cube_zoom_out),
                                ("+", "Zoom in", self._cube_zoom_in)):
            _zb = QPushButton(_sym, self.cube_hud_bar)
            _zb.setProperty("cellRole", "hud")
            _zb.setFixedSize(ui_px(26), ui_px(22))
            _zb.setToolTip(_tip)
            _zb.clicked.connect(lambda _c=False, f=_fn: [f(), self.setFocus()])
            cube_hud.addWidget(_zb)
            if _sym == "−":
                self.zoom_out_hud_btn = _zb
            else:
                self.zoom_in_hud_btn = _zb

        self.mask_hud_btn = QPushButton("Mask", self.cube_hud_bar)
        self.mask_hud_btn.setProperty("cellRole", "hud")
        self.mask_hud_btn.setCheckable(True)
        self.mask_hud_btn.setEnabled(False)
        self.mask_hud_btn.setFixedHeight(ui_px(22))
        self.mask_hud_btn.setToolTip(
            "Turn the accepted spaxel mask on/off (Maps → Mask Spaxels… to make one).\n"
            "Off shows every spaxel and lets cube fits use them; the mask is kept.")
        self.mask_hud_btn.toggled.connect(self.set_spaxel_mask_enabled)
        cube_hud.addWidget(self.mask_hud_btn)

        self.lock_hud_btn = QPushButton("Hover", self.cube_hud_bar)
        self.lock_hud_btn.setProperty("cellRole", "hud")
        self.lock_hud_btn.setCheckable(True)
        self.lock_hud_btn.setFixedHeight(ui_px(22))
        self.lock_hud_btn.setToolTip("Lock / unlock the current spaxel (Shortcut: L)")
        self.lock_hud_btn.clicked.connect(lambda _c=False: self._toggle_spaxel_lock())
        cube_hud.addWidget(self.lock_hud_btn)

        self.left_layout.addWidget(self.cube_hud_bar)

        # Canvas + overlay-style scrollbars
        self.canvas = FigureCanvas(plt.Figure())
        self._init_placeholder_canvas()
        # Window resizes and splitter drags: re-fit the margins (before the
        # canvas's own redraw) so the colorbar and labels are never pushed off.
        self.canvas.mpl_connect('resize_event', lambda _e: self._layout_cube_figure())
        # Blit background for the hover box/readout (see _cube_blit_overlays).
        self.canvas.mpl_connect('draw_event', self._on_cube_draw)

        canvas_grid = QWidget()
        canvas_grid_layout = QGridLayout(canvas_grid)
        canvas_grid_layout.setContentsMargins(0, 0, 0, 0)
        canvas_grid_layout.setSpacing(0)

        self.cube_hbar = QScrollBar(Qt.Horizontal)
        self.cube_vbar = QScrollBar(Qt.Vertical)
        self.cube_hbar.setRange(0, 1000); self.cube_vbar.setRange(0, 1000)
        self.cube_hbar.setValue(500);     self.cube_vbar.setValue(500)
        self.cube_hbar.setSingleStep(20); self.cube_vbar.setSingleStep(20)
        self.cube_hbar.setPageStep(100);  self.cube_vbar.setPageStep(100)
        self.cube_hbar.hide(); self.cube_vbar.hide()
        self._cube_scrollbar_updating = False
        self.cube_hbar.valueChanged.connect(self._cube_scrollbar_pan)
        self.cube_vbar.valueChanged.connect(self._cube_scrollbar_pan)

        canvas_grid_layout.addWidget(self.canvas,    0, 0)
        canvas_grid_layout.addWidget(self.cube_vbar, 0, 1)
        canvas_grid_layout.addWidget(self.cube_hbar, 1, 0)
        canvas_grid_layout.setColumnStretch(0, 1)
        canvas_grid_layout.setRowStretch(0, 1)
        self.left_layout.addWidget(canvas_grid, 1)
        self.left_panel.setLayout(self.left_layout)
        self.splitter.addWidget(self.left_panel)

        # ── Right column: Vertical splitter (Spectrum top / Fit Panel bottom) ──
        self.right_splitter = QSplitter(Qt.Vertical)
        self.right_splitter.setHandleWidth(5)

        self.right_panel = QWidget(self)
        self.right_layout = QVBoxLayout(self.right_panel)
        self.right_layout.setContentsMargins(0, 0, 0, 0)
        self.right_layout.setSpacing(0)

        self.spec_hud_bar = QFrame(self.right_panel)
        self.spec_hud_bar.setObjectName("canvas_hud")
        self.spec_hud_bar.setFixedHeight(ui_px(28))
        spec_hud = QHBoxLayout(self.spec_hud_bar)
        spec_hud.setContentsMargins(8, 2, 8, 2)
        spec_hud.setSpacing(4)

        self.spec_title_lbl = QLabel("Spectrum", self.spec_hud_bar)
        self.spec_title_lbl.setStyleSheet(
            f'color: #cbd5e1; font-family: "Menlo", "Monaco"; {ui_font_css("small")}')
        spec_hud.addWidget(self.spec_title_lbl)

        spec_hud.addStretch()

        # Contextual channel-map stepper inside the Spectrum HUD (visible only when C-window active)
        spec_bar = QHBoxLayout()
        spec_bar.setContentsMargins(0, 0, 4, 0)
        spec_bar.setSpacing(2)

        _cml = QLabel("Chan:")
        _cml.setStyleSheet(f"color: #94a3b8; {ui_font_css('small')}")
        spec_bar.addWidget(_cml)

        self.chanmap_prev_btn = QPushButton("−", self)
        self.chanmap_prev_btn.setProperty("cellRole", "hud")
        self.chanmap_prev_btn.setFixedSize(ui_px(20), ui_px(20))
        self.chanmap_prev_btn.setToolTip("Shift channel map selection left by 1 pixel")
        self.chanmap_prev_btn.clicked.connect(lambda: self._chanmap_shift(-1))
        spec_bar.addWidget(self.chanmap_prev_btn)

        self.chanmap_centre_btn = SpaxelButton("Pixel: —", "Channel centre")
        self.chanmap_centre_btn.setProperty("cellRole", "hud")
        self.chanmap_centre_btn.setFixedHeight(ui_px(20))
        self.chanmap_centre_btn.setMinimumWidth(ui_px(76))
        self.chanmap_centre_btn.setToolTip("Centre pixel of channel map selection — click to edit")
        self.chanmap_centre_btn.clicked.connect(self._chanmap_centre_clicked)
        spec_bar.addWidget(self.chanmap_centre_btn)

        self.chanmap_next_btn = QPushButton("+", self)
        self.chanmap_next_btn.setProperty("cellRole", "hud")
        self.chanmap_next_btn.setFixedSize(ui_px(20), ui_px(20))
        self.chanmap_next_btn.setToolTip("Shift channel map selection right by 1 pixel")
        self.chanmap_next_btn.clicked.connect(lambda: self._chanmap_shift(+1))
        spec_bar.addWidget(self.chanmap_next_btn)

        self.spec_bar_widget = QWidget()
        self.spec_bar_widget.setLayout(spec_bar)
        self.spec_bar_widget.setFixedHeight(ui_px(22))
        self.spec_bar_widget.hide()
        spec_hud.addWidget(self.spec_bar_widget)

        # Interactive drawing tool pills (teach shortcuts & highlight active drawing mode)
        self._tool_pills = {}
        for _tkey, _tlbl, _ttip in (
            ('D', 'D:Lin',    'Linear continuum: move cursor over spectrum and press D at start & end'),
            ('S', 'S:Spline', 'Spline continuum: press S over spectrum to add knots, Enter to finish'),
            ('P', 'P:Poly',   'Polynomial continuum: press P at start & end of wavelength range'),
            ('G', 'G:Line',   'Gaussian line: press G inside a region to place & size a line'),
            ('C', 'C:Chan',   'Channel map: hold C and drag on spectrum (X / V for sidebands)'),
        ):
            tb = QPushButton(_tlbl, self.spec_hud_bar)
            tb.setProperty("cellRole", "hud")
            tb.setCheckable(True)
            tb.setFixedHeight(ui_px(20))
            tb.setToolTip(_ttip)
            tb.clicked.connect(lambda _c=False, k=_tkey, tip=_ttip: self._on_tool_pill_clicked(k, tip))
            spec_hud.addWidget(tb)
            self._tool_pills[_tkey] = tb

        self.resid_toggle_btn = QPushButton("±Res", self.spec_hud_bar)
        self.resid_toggle_btn.setProperty("cellRole", "hud")
        self.resid_toggle_btn.setCheckable(True)
        self.resid_toggle_btn.setChecked(True)
        self.resid_toggle_btn.setFixedHeight(ui_px(20))
        self.resid_toggle_btn.setToolTip("Show/hide the Data − Model residual & ±1σ strip below the spectrum")
        self.resid_toggle_btn.toggled.connect(self.set_residuals_visible)
        spec_hud.addWidget(self.resid_toggle_btn)

        self.right_layout.addWidget(self.spec_hud_bar)
        self.right_panel.setLayout(self.right_layout)
        self.right_splitter.addWidget(self.right_panel)

        self.splitter.addWidget(self.right_splitter)

        self.splitter.setSizes([520, 880])
        self.splitter.setStretchFactor(0, 2)
        self.splitter.setStretchFactor(1, 3)
        self.splitter.setHandleWidth(5)
        self.splitter.setSizePolicy(
            QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

        # Shown on the divider while one side is fully hidden (see
        # _update_divider_grip). Mouse events pass through to the divider.
        handle = self.splitter.handle(1)
        self._divider_grip = QLabel(handle)
        self._divider_grip.setAlignment(Qt.AlignCenter)
        self._divider_grip.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._divider_grip.setStyleSheet(
            "background: #f59e0b; color: #14171f; font-weight: bold;")
        grip_layout = QHBoxLayout(handle)
        grip_layout.setContentsMargins(0, 0, 0, 0)
        grip_layout.addWidget(self._divider_grip)
        self._divider_grip.hide()
        self.splitter.splitterMoved.connect(lambda *_: self._update_divider_grip())

        main_layout.addWidget(self.splitter, stretch=1)

        # ── Status bar (Target Metadata pills left · File/Coords/Fit Panel right) ──
        self.status_bar = self.statusBar()
        self.status_bar.setStyleSheet(
            f"QStatusBar {{ background: #14171f; color: #94a3b8; {ui_font_css('small')} border-top: 1px solid #252b38; }}"
            "QStatusBar::item { border: none; }"
        )

        _name = df_obs.loc[0, 'sourcename']     if len(df_obs) > 0 else ''
        _z    = df_obs.loc[0, 'redshift']       if len(df_obs) > 0 else ''
        _rp   = df_obs.loc[0, 'resolvingpower'] if len(df_obs) > 0 else ''
        self.source_name_button     = SpaxelButton(f'Source: {_name}', 'Source Name')
        self.source_redshift_button = SpaxelButton(f'z: {_z}',         'Source Redshift')
        self.resolving_power_button = SpaxelButton(f'R: {_rp}',        'Resolving Power')
        for _obtn in (self.source_name_button,
                      self.source_redshift_button,
                      self.resolving_power_button):
            _obtn.setFixedHeight(ui_px(22))
            self.status_bar.addWidget(_obtn)

        self._sb_load = QProgressBar()
        self._sb_load.setRange(0, 100)
        self._sb_load.setTextVisible(True)
        self._sb_load.setFormat('Loading file %p%')
        self._sb_load.setFixedWidth(ui_px(190))
        self._sb_load.setFixedHeight(ui_px(16))
        self._sb_load.setStyleSheet(
            "QProgressBar { border: 1px solid #555; border-radius: 3px;"
            f" background: #1e1e1e; color: #eee; text-align: center; {ui_font_css('small')} }}"
            "QProgressBar::chunk { background-color: #3fbf5f; border-radius: 2px; }")
        self._sb_load.hide()
        self.status_bar.addPermanentWidget(self._sb_load)
        self._loading_file = False

        self._sb_file    = QLabel("No file loaded")
        self._sb_spaxel  = QLabel("")
        self._sb_radec   = QLabel("")
        self._sb_snr     = QLabel("")
        for lbl in (self._sb_file, self._sb_spaxel, self._sb_radec, self._sb_snr):
            lbl.setStyleSheet("color: #ccc; padding: 0 8px;")
            self.status_bar.addPermanentWidget(lbl)

        self.open_fit_params_button = QPushButton("▲  Workbench · Fit Parameters", self)
        self.open_fit_params_button.setFixedHeight(ui_px(22))
        self.open_fit_params_button.setToolTip("Open / collapse the Workbench and show Fit Parameters (Cmd/Ctrl+J)")
        self.open_fit_params_button.clicked.connect(self.toggle_fit_params_dock)
        self.status_bar.addPermanentWidget(self.open_fit_params_button)

        # Set up central widget
        central_widget = QWidget()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)

        # Handle and separator styles are defined in QDarkOrange_style.qss

        # Ensure the window comes to the front
        self.raise_()
        self.activateWindow()

        # Enable mouse tracking for the white-light image
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.mpl_connect('motion_notify_event', self._sky_catalog_hover)
        self.canvas.mpl_connect('button_press_event', self._sky_catalog_press)
        self.canvas.mpl_connect('button_release_event', self._sky_catalog_click)
        self.canvas.mpl_connect('scroll_event', self._cube_on_scroll)
        self.canvas.mpl_connect('button_press_event', self._cube_pan_start)
        self.canvas.mpl_connect('button_press_event', self._cube_bc_press)
        self.canvas.mpl_connect('button_press_event', self._on_cube_context_menu)
        self.canvas.mpl_connect('motion_notify_event', self._cube_pan_move)
        self.canvas.mpl_connect('motion_notify_event', self._cube_bc_drag)
        self.canvas.mpl_connect('button_release_event', self._cube_pan_end)
        self.canvas.mpl_connect('button_release_event', self._cube_bc_release)
        self._cube_pan_active = False
        self._cube_pan_start_pos = None
        self._cube_pan_start_xlim = None
        self._cube_pan_start_ylim = None

        self.cursor_pos = None

        # Drop a FITS file anywhere on the window to load it. Qt propagates a
        # drag up to the first ancestor that accepts drops, so the window sees
        # drops over the canvases and toolbars for free -- but a QLineEdit
        # accepts drops itself and would paste the path instead. Nothing in
        # this window wants a text drop, so the whole tree defers to us.
        self.setAcceptDrops(True)
        for _w in self.findChildren(QtWidgets.QWidget):
            if _w.acceptDrops():
                _w.setAcceptDrops(False)

        # Eagerly construct the Fit Parameters dock (initially hidden) so every
        # top-of-screen menu action works immediately on launch.
        self._init_fit_params_dock()
        self.setMenuBar(self.create_menu_bar_VisualizerWindow())

    # ── Cube viewport zoom ────────────────────────────────────────────────────


    def _cube_scrollbar_pan(self):
        """Pan the cube axes from scrollbar position (0-1000 range)."""
        if self._cube_scrollbar_updating:
            return
        if not hasattr(self, 'ax') or self.ax is None:
            return
        ext = self._cube_field_extent()
        if ext is None:
            return

        x0, x1, y0, y1 = ext
        img_w = abs(x1 - x0)
        img_h = abs(y1 - y0)

        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        view_w = abs(xlim[1] - xlim[0])
        view_h = abs(ylim[1] - ylim[0])

        pan_w = max(img_w - view_w, 0)
        pan_h = max(img_h - view_h, 0)

        frac_h = self.cube_hbar.value() / 1000.0
        frac_v = 1.0 - self.cube_vbar.value() / 1000.0  # invert: 0=top

        cx = x0 + view_w / 2 + frac_h * pan_w
        cy = y0 + view_h / 2 + frac_v * pan_h

        self.ax.set_xlim(cx - view_w / 2, cx + view_w / 2)
        self.ax.set_ylim(cy - view_h / 2, cy + view_h / 2)
        self.canvas.draw_idle()

    def _cube_update_scrollbars(self):
        """Sync scrollbar positions to current axes limits and show/hide them.
        
        Bars are only visible when the view is smaller than the image
        (i.e. the user is zoomed in enough that parts of the image are hidden).
        """
        if not hasattr(self, 'ax') or self.ax is None:
            return
        if not hasattr(self, 'cube_hbar'):
            return
        ext = self._cube_field_extent()
        if ext is None:
            return

        x0, x1, y0, y1 = ext
        img_w = abs(x1 - x0)
        img_h = abs(y1 - y0)

        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        view_w = abs(xlim[1] - xlim[0])
        view_h = abs(ylim[1] - ylim[0])

        pan_w = img_w - view_w
        pan_h = img_h - view_h

        self._cube_scrollbar_updating = True

        # Horizontal bar
        if pan_w > 1e-6:
            cx = (xlim[0] + xlim[1]) / 2
            frac_h = np.clip((cx - (x0 + view_w / 2)) / pan_w, 0, 1)
            self.cube_hbar.setValue(int(frac_h * 1000))
            self.cube_hbar.show()
        else:
            self.cube_hbar.setValue(500)
            self.cube_hbar.hide()

        # Vertical bar
        if pan_h > 1e-6:
            cy = (ylim[0] + ylim[1]) / 2
            frac_v = np.clip((cy - (y0 + view_h / 2)) / pan_h, 0, 1)
            self.cube_vbar.setValue(int((1 - frac_v) * 1000))
            self.cube_vbar.show()
        else:
            self.cube_vbar.setValue(500)
            self.cube_vbar.hide()

        self._cube_scrollbar_updating = False

    def _bc_target_layer(self):
        """The sky layer a brightness/contrast drag should change: the image
        layer selected in the Sky Layers window while that window is open.
        None means the cube (window closed, or the Cube row selected)."""
        if not self.tool_host.is_open('sky'):
            return None
        layer = self.sky.get(getattr(self, '_sky_selected', None))
        if layer is None or layer.kind != 'image':
            return None
        return layer if layer.id in getattr(self, '_sky_artist_by_id', {}) else None

    def _cube_bc_press(self, event):
        """Start brightness/contrast drag on left-click (button 1) in the cube axes.
        Acts on the selected sky layer while the Sky Layers window is open."""
        if event.button != 1 or event.inaxes != self.ax:
            return
        self._bc_layer = self._bc_target_layer()
        if self._bc_layer is not None:
            self._bc_b0, self._bc_c0 = self._bc_layer.brightness, self._bc_layer.contrast
        else:
            cube = getattr(self, '_cube_artist', None)
            if cube is None or cube.axes is not self.ax:
                return
            self._bc_vmin0, self._bc_vmax0 = cube.get_clim()
        self._bc_drag_start  = (event.x, event.y)  # pixels, not data coords
        self._bc_drag_active = True

    def _cube_bc_drag(self, event):
        """Adjust brightness (left/right) and contrast (up/down) during drag."""
        if not self._bc_drag_active or event.inaxes != self.ax:
            return
        if event.x is None or event.y is None:
            return

        dx = event.x - self._bc_drag_start[0]   # pixels rightward
        dy = event.y - self._bc_drag_start[1]   # pixels upward

        layer = getattr(self, '_bc_layer', None)
        if layer is not None:
            # Same feel as the cube: right = brighter, up = less contrast; the
            # ranges are those of the window's sliders.
            layer.brightness = float(np.clip(self._bc_b0 + dx / 300.0, -1.0, 1.0))
            layer.contrast = float(np.clip(self._bc_c0 / 10 ** (dy / 300.0), 0.1, 3.0))
            self._sky_apply_bc(layer)
            self._sky_bind_props()          # keep the window's sliders in step
            return

        span = self._bc_vmax0 - self._bc_vmin0
        if span == 0:
            span = 1.0

        # Sensitivity: 300 px of drag = 1 full span shift/scale
        # Left/right = brightness (shift midpoint); up/down = contrast (scale span)
        brightness_shift = (dx / 300.0) * span   # right = brighter
        contrast_scale   = 10 ** (dy / 300.0)    # up = wider range (less contrast)

        mid = (self._bc_vmin0 + self._bc_vmax0) / 2 + brightness_shift
        half = (span / 2) * contrast_scale

        # The cube image only — sky layers keep their own display settings.
        cube = getattr(self, '_cube_artist', None)
        if cube is not None:
            cube.set_clim(mid - half, mid + half)
        self.canvas.draw_idle()

    def _cube_bc_release(self, event):
        """End brightness/contrast drag."""
        if event.button == 1:
            self._bc_drag_active = False
            self._bc_layer = None

    def _cube_field_extent(self):
        """Return (x0, x1, y0, y1) of the full displayed field.

        The union of the cube image and every drawn sky layer (layers usually
        cover ~3x the cube), so the user can pan and zoom out into the
        surrounding field. Extents are as drawn, i.e. after rotate/flip.
        """
        if not hasattr(self, 'ax') or self.ax is None:
            return None
        imgs = [a for a in [getattr(self, '_cube_artist', None)] + list(self._sky_artists)
                if a is not None and a.axes is self.ax and hasattr(a, 'get_extent')]
        if not imgs:
            return None
        exts = []
        for l in self.sky.layers:          # sources found around the cube are reachable too
            if l.kind == 'catalog' and len(l):
                x, y = self._sky_catalog_xy(l)
                exts.append((x.min() - 1, x.max() + 1, y.min() - 1, y.max() + 1))
        for a in imgs:
            x0, x1, y0, y1 = a.get_extent()
            exts.append((min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)))
        return (min(e[0] for e in exts), max(e[1] for e in exts),
                min(e[2] for e in exts), max(e[3] for e in exts))

    def _cube_clamp_limits(self, xlim, ylim):
        """Clamp xlim/ylim so the view never pans outside the image bounds."""
        ext = self._cube_field_extent()
        if ext is None:
            return xlim, ylim
        x0, x1, y0, y1 = ext
        half_w = (xlim[1] - xlim[0]) / 2
        half_h = (ylim[1] - ylim[0]) / 2
        cx = np.clip((xlim[0] + xlim[1]) / 2, x0 + half_w, x1 - half_w)
        cy = np.clip((ylim[0] + ylim[1]) / 2, y0 + half_h, y1 - half_h)
        return (cx - half_w, cx + half_w), (cy - half_h, cy + half_h)

    def _cube_on_scroll(self, event):
        """Pan the cube image on trackpad/mouse scroll.
        
        Vertical scroll (step) pans up/down.
        Horizontal scroll (guiEvent with angleDeltaX) pans left/right.
        Hold Ctrl to pan horizontally on a one-axis scroll device.
        """
        if not hasattr(self, 'ax') or self.ax is None:
            return
        if event.inaxes != self.ax:
            return

        xlim = list(self.ax.get_xlim())
        ylim = list(self.ax.get_ylim())
        pan_frac = 0.1  # 10% of current view per scroll step

        dx = (xlim[1] - xlim[0]) * pan_frac
        dy = (ylim[1] - ylim[0]) * pan_frac

        # Dominant-axis locking: whichever axis has the larger delta wins,
        # preventing diagonal drift on trackpads.
        vert_raw = 0
        horiz_raw = 0
        if hasattr(event, 'guiEvent') and event.guiEvent is not None:
            ge = event.guiEvent
            if hasattr(ge, 'angleDelta'):
                horiz_raw = ge.angleDelta().x()
                vert_raw  = ge.angleDelta().y()

        if abs(horiz_raw) > abs(vert_raw) and horiz_raw != 0:
            # Pure horizontal gesture → pan left/right only
            direction = -1 if horiz_raw > 0 else 1
            xlim[0] += direction * dx
            xlim[1] += direction * dx
        else:
            # Vertical scroll (wheel or dominant vertical gesture) → pan up/down
            if vert_raw != 0:
                direction = 1 if vert_raw > 0 else -1
            else:
                direction = 1 if event.button == 'up' else -1
            ylim[0] += direction * dy
            ylim[1] += direction * dy

        xlim, ylim = self._cube_clamp_limits(xlim, ylim)
        self.ax.set_xlim(xlim)
        self.ax.set_ylim(ylim)
        self.canvas.draw_idle()
        self._cube_update_scrollbars()

    def _cube_pan_start(self, event):
        """Begin middle-mouse-button drag pan."""
        if event.button == 2 and event.inaxes == self.ax:
            self._cube_pan_active = True
            self._cube_pan_start_pos = (event.xdata, event.ydata)
            self._cube_pan_start_xlim = list(self.ax.get_xlim())
            self._cube_pan_start_ylim = list(self.ax.get_ylim())

    def _cube_pan_move(self, event):
        """Pan while middle-mouse button is held."""
        if not self._cube_pan_active or event.inaxes != self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        dx = self._cube_pan_start_pos[0] - event.xdata
        dy = self._cube_pan_start_pos[1] - event.ydata
        xlim = [self._cube_pan_start_xlim[0] + dx,
                self._cube_pan_start_xlim[1] + dx]
        ylim = [self._cube_pan_start_ylim[0] + dy,
                self._cube_pan_start_ylim[1] + dy]
        xlim, ylim = self._cube_clamp_limits(xlim, ylim)
        self.ax.set_xlim(xlim)
        self.ax.set_ylim(ylim)
        self.canvas.draw_idle()
        self._cube_update_scrollbars()

    def _cube_pan_end(self, event):
        """End middle-mouse-button drag pan."""
        if event.button == 2:
            self._cube_pan_active = False
            self._cube_pan_start_pos = None

    def _cube_zoom_apply(self, zoom_level=None, mode=None):
        """Apply zoom to the cube axes.
        
        zoom_level: float multiplier (1.0 = fit window, 2.0 = 200%, etc.)
        mode: 'fit_window' | 'fit_width' | 'fit_height' | None (use zoom_level)
        """
        if not hasattr(self, 'ax') or self.ax is None:
            return

        # Natural extent of the image in data coords
        imgs = [c for c in self.ax.get_children()
                if hasattr(c, 'get_extent') and callable(c.get_extent)]
        if not imgs:
            return
        x0, x1, y0, y1 = imgs[0].get_extent()  # (left, right, bottom, top)
        img_w = abs(x1 - x0)
        img_h = abs(y1 - y0)
        cx = (x0 + x1) / 2
        cy = (y0 + y1) / 2

        canvas_w = self.canvas.width()
        canvas_h = self.canvas.height()
        if canvas_w == 0 or canvas_h == 0:
            return

        if mode == 'fit_window':
            self.ax.set_xlim(x0, x1)
            self.ax.set_ylim(y0, y1)
            self._cube_zoom_level = 1.0
        elif mode == 'fit_width':
            # Scale so image width fills canvas; crop/pad height
            scale = img_w / img_w  # width always fits
            half_h = (img_w / canvas_w * canvas_h) / 2
            self.ax.set_xlim(x0, x1)
            self.ax.set_ylim(cy - half_h, cy + half_h)
            self._cube_zoom_level = 1.0
        elif mode == 'fit_height':
            half_w = (img_h / canvas_h * canvas_w) / 2
            self.ax.set_xlim(cx - half_w, cx + half_w)
            self.ax.set_ylim(y0, y1)
            self._cube_zoom_level = 1.0
        else:
            # Percentage zoom: zoom_level=1 shows the full image,
            # zoom_level=2 shows half the image (2× magnification), etc.
            half_w = img_w / (2 * zoom_level)
            half_h = img_h / (2 * zoom_level)
            # Keep centre fixed
            cur_xlim = self.ax.get_xlim()
            cur_ylim = self.ax.get_ylim()
            cur_cx = (cur_xlim[0] + cur_xlim[1]) / 2
            cur_cy = (cur_ylim[0] + cur_ylim[1]) / 2
            # Clamp centre against the full field (the larger background extent
            # when one is loaded) so zooming out stays centred and reveals the
            # surrounding field rather than pinning to the cube edge.
            fx0, fx1, fy0, fy1 = self._cube_field_extent() or (x0, x1, y0, y1)
            cur_cx = np.clip(cur_cx, min(fx0 + half_w, fx1 - half_w),
                                     max(fx0 + half_w, fx1 - half_w))
            cur_cy = np.clip(cur_cy, min(fy0 + half_h, fy1 - half_h),
                                     max(fy0 + half_h, fy1 - half_h))
            self.ax.set_xlim(cur_cx - half_w, cur_cx + half_w)
            self.ax.set_ylim(cur_cy - half_h, cur_cy + half_h)
            self._cube_zoom_level = zoom_level

        self.canvas.draw_idle()
        self._cube_update_scrollbars()

    def _cube_zoom_in(self):
        lvls = self._zoom_levels
        idx = min(range(len(lvls)), key=lambda i: abs(lvls[i] - self._cube_zoom_level))
        new_idx = min(idx + 1, len(lvls) - 1)
        self._cube_zoom_level = lvls[new_idx]
        self._sync_zoom_combo()
        self._cube_zoom_apply(zoom_level=self._cube_zoom_level)

    def _cube_zoom_out(self):
        lvls = self._zoom_levels
        idx = min(range(len(lvls)), key=lambda i: abs(lvls[i] - self._cube_zoom_level))
        new_idx = max(idx - 1, 0)
        self._cube_zoom_level = lvls[new_idx]
        self._sync_zoom_combo()
        self._cube_zoom_apply(zoom_level=self._cube_zoom_level)

    def _sync_zoom_combo(self):
        """Update the combo text to reflect current zoom level without triggering signal."""
        pct_map = {
            1/32: "3.125%", 1/16: "6.25%", 1/8: "12.5%", 1/4: "25%",
            1/2: "50%", 1: "100%", 2: "200%", 4: "400%",
            8: "800%", 16: "1600%", 32: "3200%"
        }
        label = pct_map.get(self._cube_zoom_level, f"{int(self._cube_zoom_level*100)}%")
        self.zoom_combo.blockSignals(True)
        self.zoom_combo.setCurrentText(label)
        self.zoom_combo.blockSignals(False)

    def _cube_zoom_combo_changed(self, text):
        mode_map = {
            "Fit window": ("fit_window", 1.0),
            "Fit width":  ("fit_width",  1.0),
            "Fit height": ("fit_height", 1.0),
        }
        pct_map = {
            "3.125%": 1/32, "6.25%": 1/16, "12.5%": 1/8, "25%": 1/4,
            "50%": 1/2, "100%": 1, "200%": 2, "400%": 4,
            "800%": 8, "1600%": 16, "3200%": 32
        }
        if text in mode_map:
            mode, lvl = mode_map[text]
            self._cube_zoom_level = lvl
            self._cube_zoom_apply(mode=mode)
        elif text in pct_map:
            lvl = pct_map[text]
            self._cube_zoom_level = lvl
            self._cube_zoom_apply(zoom_level=lvl)

    # ── Cube image transform (rotate/flip) ───────────────────────────────────

    def _cube_get_transformed_data(self):
        """Apply current rotation and flip to _last_data and return the result.

        Verified empirically:
          k=1 → 90° CW visual rotation  (with imshow origin=lower)
          k=2 → 180°, k=3 → 270° CW
        _cube_rotation stores k directly (0-3).
        """
        if not hasattr(self, '_last_data') or self._last_data is None:
            return None
        data = self._last_data
        if getattr(self, '_last_from_fits', False):
            img = np.nansum(data, axis=0).astype(np.float64)
        else:
            img = np.array(data, dtype=np.float64)

        self._cube_orig_shape = img.shape  # (ny_orig, nx_orig)

        k = getattr(self, '_cube_rotation', 0) % 4
        if k:
            img = np.rot90(img, k=k)

        if getattr(self, '_cube_flip_h', False):
            img = np.fliplr(img)
        if getattr(self, '_cube_flip_v', False):
            img = np.flipud(img)
        return img

    def _snr_contour_clear(self):
        """Drop the S/N contour artists, if any are still on the axes."""
        cs = getattr(self, '_snr_contour', None)
        if cs is None:
            return
        try:
            cs.remove()
        except Exception:
            # Older matplotlib exposes the line collections instead.
            for coll in getattr(cs, 'collections', []):
                try:
                    coll.remove()
                except Exception:
                    pass
        self._snr_contour = None

    def draw_snr_contour(self, redraw=True):
        """(Re)draw the red S/N-mask contour if it is switched on.

        Called from `draw_image`'s overlay-restore block, so the contour
        survives everything that rebuilds the figure — a colormap or stretch
        change, a rotation, a spatial mask, a parameter map, a Rectify pass.
        Before this it was drawn once by "Calculate S/N map" and silently lost
        on the next redraw, which is the same latent bug the selection box had.

        The contour is drawn in display coordinates, so the map is put through
        the same rotate/flip as the image; otherwise it would sit at the
        original orientation over a transformed field.
        """
        self._snr_contour_clear()
        if not getattr(self, '_show_snr_contour', False):
            if redraw:
                self.canvas.draw_idle()
            return
        smap = globals().get('snr_map', None)
        if smap is None or not np.ndim(smap) == 2 or not np.isfinite(smap).any():
            if redraw:
                self.canvas.draw_idle()
            return
        level = _safe_float(globals().get('snr_value', 0))
        if not np.isfinite(level):
            return

        img = np.asarray(smap, dtype=float)
        k = getattr(self, '_cube_rotation', 0) % 4
        if k:
            img = np.rot90(img, k=k)
        if getattr(self, '_cube_flip_h', False):
            img = np.fliplr(img)
        if getattr(self, '_cube_flip_v', False):
            img = np.flipud(img)
        if getattr(self, 'ax', None) is None:
            return
        try:
            with warnings.catch_warnings():
                # An all-one-side map has no contour to draw; that is an answer,
                # not a problem.
                warnings.simplefilter('ignore')
                self._snr_contour = self.ax.contour(
                    img, levels=[level], colors='red', linewidths=1.5)
        except Exception as e:
            print(f'S/N contour could not be drawn: {type(e).__name__}: {e}')
            self._snr_contour = None
        if redraw:
            self.canvas.draw_idle()

    def set_snr_contour_visible(self, on):
        """Turn the S/N contour on or off and remember the choice."""
        self._show_snr_contour = bool(on)
        if getattr(self, 'snr_contour_toggle', None) is not None:
            b = self.snr_contour_toggle
            b.blockSignals(True); b.setChecked(self._show_snr_contour); b.blockSignals(False)
        for act in (getattr(self, '_act_snr_contour', None),
                    getattr(self, '_act_snr_contour_view', None)):
            if act is not None:
                act.blockSignals(True); act.setChecked(self._show_snr_contour); act.blockSignals(False)
        self.draw_snr_contour()

    def _cube_transform_coords(self, xd, yd):
        """Map display coords (after rotate/flip) back to original data coords.

        Inverse formulas verified against np.rot90 + imshow(origin=lower):
          k=0: x_orig=xd,          y_orig=yd
          k=1: x_orig=nx_orig-1-yd, y_orig=xd
          k=2: x_orig=nx_orig-1-xd, y_orig=ny_orig-1-yd
          k=3: x_orig=yd,           y_orig=ny_orig-1-xd
        Flips are applied before rotation in the forward pass, so undo after.
        """
        if not hasattr(self, '_cube_orig_shape'):
            return int(round(xd)), int(round(yd))
        ny_orig, nx_orig = self._cube_orig_shape

        # Undo flips first (they were applied after rotation in the forward pass)
        x, y = xd, yd
        # Need the rotated shape to undo flips correctly
        k = getattr(self, '_cube_rotation', 0) % 4
        if k in (1, 3):
            ny_rot, nx_rot = nx_orig, ny_orig
        else:
            ny_rot, nx_rot = ny_orig, nx_orig
        if getattr(self, '_cube_flip_h', False):
            x = nx_rot - 1 - x
        if getattr(self, '_cube_flip_v', False):
            y = ny_rot - 1 - y

        # Undo rotation
        if k == 0:
            x_orig, y_orig = x, y
        elif k == 1:
            x_orig, y_orig = nx_orig - 1 - y, x
        elif k == 2:
            x_orig, y_orig = nx_orig - 1 - x, ny_orig - 1 - y
        else:  # k == 3
            x_orig, y_orig = y, ny_orig - 1 - x

        return int(round(x_orig)), int(round(y_orig))

    def _cube_display_xy(self, x, y):
        """Original cube (x, y) -> where that spaxel is drawn after rotate / flip
        (the inverse of _cube_transform_coords). Every marker placed on the cube
        must go through this, or it lands on another spaxel once the view turns."""
        xd, yd = hcsky.view_points([x], [y], self._sky_view())
        return float(xd[0]), float(yd[0])

    def _cube_view_2d(self, arr):
        """A (ny, nx[, c]) array in original orientation, rotated / flipped like
        the displayed image."""
        return hcsky.view_image(np.asarray(arr), (0, 1, 0, 1), self._sky_view())[0]

    def _place_spaxel_box(self, rect, x, y):
        """Put a 1×1 spaxel marker on original-cube spaxel (x, y)."""
        xd, yd = self._cube_display_xy(x, y)
        rect.set_xy((xd - 0.5, yd - 0.5))

    def _cube_redraw_transformed(self):
        """Redraw the cube image with the current transform + toolbar settings."""
        img = self._cube_get_transformed_data()
        if img is None:
            return
        self._applying_transform = True
        try:
            self.draw_image(img, cmap=self._last_cmap, scale=self._last_scale, from_fits=False)
        finally:
            self._applying_transform = False

    def _cube_rotate(self, degrees):
        """Rotate the cube image. degrees=90 → CW, degrees=-90 → CCW."""
        steps = (degrees // 90) % 4
        self._cube_rotation = (getattr(self, '_cube_rotation', 0) + steps) % 4
        self._cube_redraw_transformed()

    def _cube_flip(self, axis):
        """Flip the cube image horizontally ('h') or vertically ('v')."""
        if axis == 'h':
            self._cube_flip_h = not getattr(self, '_cube_flip_h', False)
        else:
            self._cube_flip_v = not getattr(self, '_cube_flip_v', False)
        self._cube_redraw_transformed()

    # ── Cube axis coord label toggle (X/Y ↔ RA/Dec) ──────────────────────────

    def _cube_toggle_coords(self):
        """Toggle cube axis tick labels between pixel X/Y and RA/Dec."""
        if not hasattr(self, 'ax') or self.ax is None:
            return
        mode = getattr(self, '_cube_coords_mode', 'xy')
        if mode == 'xy':
            self._cube_coords_mode = 'radec'
            if getattr(self, 'coords_toggle_btn', None) is not None:
                self.coords_toggle_btn.setText('RA/Dec')
            self._cube_apply_radec_labels()
        else:
            self._cube_coords_mode = 'xy'
            if getattr(self, 'coords_toggle_btn', None) is not None:
                self.coords_toggle_btn.setText('X/Y')
            self._cube_apply_xy_labels()
        act = getattr(self, '_act_radec_coords', None)
        if act is not None:
            act.blockSignals(True)
            act.setChecked(self._cube_coords_mode == 'radec')
            act.blockSignals(False)
        self.canvas.draw_idle()

    def _cube_apply_xy_labels(self):
        """Set cube axes to plain pixel X/Y ticks."""
        if not hasattr(self, 'ax') or self.ax is None:
            return
        self.ax.xaxis.set_major_formatter(plt.ScalarFormatter())
        self.ax.yaxis.set_major_formatter(plt.ScalarFormatter())
        self.ax.set_xlabel('X (pixels)')
        self.ax.set_ylabel('Y (pixels)')
        # Restore auto pixel ticks
        self.ax.xaxis.set_major_locator(plt.AutoLocator())
        self.ax.yaxis.set_major_locator(plt.AutoLocator())

    def _cube_apply_radec_labels(self):
        """Set cube axes to RA/Dec tick labels derived from WCS."""
        if not hasattr(self, 'ax') or self.ax is None:
            return
        # Build tick positions and labels from the current pixel grid
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        # Sample ~5 evenly-spaced pixel positions across each axis
        x_pix = np.linspace(max(0, int(xlim[0])), int(xlim[1]), 5).astype(int)
        y_pix = np.linspace(max(0, int(ylim[0])), int(ylim[1]), 5).astype(int)

        try:
            ra_vals,  _ = self.pixel_to_ra_dec(x_pix, np.full_like(x_pix, int((ylim[0]+ylim[1])/2)))
            _,  dec_vals = self.pixel_to_ra_dec(np.full_like(y_pix, int((xlim[0]+xlim[1])/2)), y_pix)

            x_labels = [self.decimal_to_sexagesimal(float(r), is_ra=True)  for r in ra_vals]
            y_labels = [self.decimal_to_sexagesimal(float(d), is_ra=False) for d in dec_vals]

            self.ax.set_xticks(x_pix)
            self.ax.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=ui_fs(7))
            self.ax.set_yticks(y_pix)
            self.ax.set_yticklabels(y_labels, fontsize=ui_fs(7))
            self.ax.set_xlabel('RA (J2000)')
            self.ax.set_ylabel('Dec (J2000)')
        except Exception as e:
            print(f"RA/Dec label error: {e}")
            self._cube_apply_xy_labels()

    # ── Sky Layers (HyperCube_Sky; spec: HyperCube_Sky_SPEC.md) ──────────────
    # Any number of imaging layers under/over the cube, each with its own
    # visibility, opacity and display settings, plus one shared registration
    # nudge. The cube is a row in the same stack. Layer data live in
    # self.sky (HyperCube_Sky.LayerStack, Qt-free); this section draws them and
    # provides the floating Sky Layers window.

    _SKY_COMBO_QSS = (
        "QComboBox { color: #eff0f1; background-color: #3c3f41; border: 1px solid #555; padding: 0 4px; }"
        "QComboBox:disabled { color: #6b7280; background-color: #2a2c2e; border: 1px solid #3a3d40; }"
        "QComboBox::drop-down { border: none; }"
        "QComboBox QAbstractItemView { color: #eff0f1; background-color: #3c3f41;"
        "  selection-background-color: #d7801a; selection-color: #000; border: 1px solid #555; }"
    )
    _SKY_BTN_QSS = (
        "QPushButton { background-color:#3c3f41; color:#eff0f1; border:1px solid #666;"
        "  border-radius:3px; padding:2px 8px; }"
        "QPushButton:hover { background-color:#d7801a; color:#000; }"
    )

    def _sky_view(self):
        """(k, flip_h, flip_v, (ny, nx) of the original cube): the transform the
        cube image is drawn with, applied to every layer too."""
        shape = getattr(self, '_cube_orig_shape', None)
        if shape is None and FITS_DATA is not None:
            shape = tuple(FITS_DATA.shape[-2:])
        return (getattr(self, '_cube_rotation', 0) % 4,
                bool(getattr(self, '_cube_flip_h', False)),
                bool(getattr(self, '_cube_flip_v', False)),
                tuple(shape) if shape is not None else (1, 1))

    def _sky_display(self, layer):
        """A layer's normalised array BEFORE brightness/contrast, cached until its
        stretch or scale changes (normalising a megapixel image costs ~0.1 s).
        Brightness/contrast are applied on top by `_sky_bc_pixels` / set_clim,
        so dragging them never re-normalises."""
        cache = self.__dict__.setdefault('_sky_display_cache', {})
        key = (layer.stretch, layer.scale, id(layer.data))
        hit = cache.get(layer.id)
        if hit is not None and hit[0] == key:
            return hit[1]
        base = hcsky.normalize(layer.data, layer.stretch, layer.scale).astype(np.float32)
        cache[layer.id] = (key, base)
        return base

    def _sky_layer_pixels(self, layer):
        """(array to imshow, clim) for a layer in the current view: single-band
        layers carry brightness/contrast in the clim; colour layers in pixels.

        Cached on everything it depends on, and colour layers are handed over as
        RGBA uint8: recomputing brightness/contrast on a 3000-px colour image and
        letting matplotlib convert RGB float -> RGBA on every draw cost ~150 ms
        per redraw, paid again on every channel-map step."""
        base = self._sky_display(layer)
        x0, x1, y0, y1 = layer.extent
        dx, dy = self.sky.dx + layer.dx, self.sky.dy + layer.dy
        view = self._sky_view()
        key = (id(base), float(layer.brightness), float(layer.contrast), tuple(layer.extent),
               float(dx), float(dy), repr(view))
        cache = self.__dict__.setdefault('_sky_pixels_cache', {})
        hit = cache.get(layer.id)
        if hit is not None and hit[0] == key:
            return hit[1]
        if layer.is_rgb:
            rgb = hcsky.apply_bc(base, layer.brightness, layer.contrast)
            bad = ~np.isfinite(rgb).all(axis=-1)
            arr = np.empty(rgb.shape[:2] + (4,), np.uint8)
            arr[..., :3] = np.round(np.nan_to_num(rgb) * 255.0)
            arr[..., 3] = np.where(bad, 0, 255)
            clim = (0.0, 1.0)
        else:
            arr, clim = base, hcsky.bc_clim(layer.brightness, layer.contrast)
        arr, ext = hcsky.view_image(arr, (x0 + dx, x1 + dx, y0 + dy, y1 + dy), view)
        out = (np.ascontiguousarray(arr), ext, clim)
        cache[layer.id] = (key, out)
        return out

    def _sky_apply_bc(self, layer):
        """Update one drawn layer after a brightness/contrast change — no re-render."""
        art = getattr(self, '_sky_artist_by_id', {}).get(layer.id)
        if art is None:
            self._render_sky_layers()
            return
        if layer.is_rgb:
            arr, _ext, _clim = self._sky_layer_pixels(layer)
            art.set_data(arr)
        else:
            art.set_clim(*hcsky.bc_clim(layer.brightness, layer.contrast))
        self.canvas.draw_idle()

    def _render_sky_layers(self, redraw=True):
        """Draw the whole stack on self.ax: one image per visible sky layer at
        its stack position, and the cube's own alpha/visibility/stack position.
        Keeps the current zoom."""
        ax = getattr(self, 'ax', None)
        if ax is None:
            return
        for a in self._sky_artists:
            try:
                a.remove()
            except Exception:
                pass
        self._sky_artists = []
        self._sky_artist_by_id = {}
        cube_art = getattr(self, '_cube_artist', None)
        if cube_art is not None and cube_art.axes is not ax:
            cube_art = None
        prev_xlim, prev_ylim = ax.get_xlim(), ax.get_ylim()
        for i, layer in enumerate(self.sky.layers):
            z = self.sky.zorder(i)
            if layer.kind == 'cube':
                if cube_art is not None:
                    cube_art.set_zorder(z)
                    cube_art.set_alpha(float(layer.opacity))
                    cube_art.set_visible(bool(layer.visible))
                continue
            if layer.kind == 'catalog':
                self._sky_draw_catalog(ax, layer, z)
                continue
            arr, ext, (vmin, vmax) = self._sky_layer_pixels(layer)
            art = ax.imshow(arr, origin='lower', extent=ext, zorder=z,
                            alpha=float(layer.opacity),
                            cmap=None if layer.is_rgb else layer.cmap, vmin=vmin, vmax=vmax)
            art.set_visible(bool(layer.visible))
            self._sky_artists.append(art)
            self._sky_artist_by_id[layer.id] = art
        if cube_art is not None:      # imshow re-autoscales; the view must not move
            ax.set_xlim(prev_xlim)
            ax.set_ylim(prev_ylim)
        self._sky_draw_ring()
        if redraw:
            self.canvas.draw_idle()

    def _sky_set_opacity(self, layer_id, value):
        """Opacity (0–100) of one layer: changes the drawn artist only."""
        layer = self.sky.get(layer_id)
        if layer is None:
            return
        layer.opacity = value / 100.0
        art = (getattr(self, '_cube_artist', None) if layer.kind == 'cube'
               else getattr(self, '_sky_artist_by_id', {}).get(layer_id))
        if art is not None:
            art.set_alpha(layer.opacity)
            if layer.kind == 'catalog' and layer.labels:
                self._render_sky_layers(redraw=False)
            self.canvas.draw_idle()
        if layer.kind == 'cube' and self.cube_opacity_slider.value() != value:
            self.cube_opacity_slider.blockSignals(True)
            self.cube_opacity_slider.setValue(value)
            self.cube_opacity_slider.blockSignals(False)

    def _sky_set_visible(self, layer_id, on):
        layer = self.sky.get(layer_id)
        if layer is None:
            return
        layer.visible = bool(on)
        if layer.kind == 'catalog':          # its labels and ring follow
            self._render_sky_layers()
            return
        art = (getattr(self, '_cube_artist', None) if layer.kind == 'cube'
               else getattr(self, '_sky_artist_by_id', {}).get(layer_id))
        if art is not None:
            art.set_visible(layer.visible)
            self.canvas.draw_idle()

    def _cube_opacity_changed(self, value):
        """Toolbar α slider: the cube row's opacity."""
        self._sky_set_opacity('cube', int(value))
        self._sky_refresh_rows()

    def _clear_bkg_image(self):
        """Remove every sky layer and give the cube back full opacity."""
        self.sky.clear_sky()
        self.sky.cube.opacity = 1.0
        self.sky.cube.visible = True
        self._sky_selected = 'cube'
        self.__dict__.pop('_sky_display_cache', None); self.__dict__.pop('_sky_pixels_cache', None)
        self._render_sky_layers()
        if hasattr(self, '_cube_opacity_lbl'):
            self._cube_opacity_lbl.setVisible(False)
        self.cube_opacity_slider.setVisible(False)
        self.cube_opacity_slider.blockSignals(True)
        self.cube_opacity_slider.setValue(100)
        self.cube_opacity_slider.blockSignals(False)
        self._sky_refresh_rows()

    # ── background work (network) ───────────────────────────────────────────
    def _sky_run(self, fn, on_done, on_fail=None):
        """Run `fn()` (Qt-free) on a worker thread; `on_done(result)` or
        `on_fail(message)` runs back on the GUI thread. The task is referenced
        until it finishes so Python does not collect it mid-run."""
        tasks = self.__dict__.setdefault('_sky_tasks', set())
        task = _BackgroundTask(fn, self)
        tasks.add(task)

        def _safe(cb, arg):
            try:
                cb(arg)
            except RuntimeError:
                pass        # a widget it touched was closed meanwhile
        task.done.connect(lambda r: _safe(on_done, r))
        if on_fail is not None:
            task.failed.connect(lambda m: _safe(on_fail, m))
        task.finished.connect(lambda t=task: (tasks.discard(t), t.deleteLater(),
                                              self._sky_status_busy()))
        task.start()
        self._sky_status_busy()
        return task

    def _sky_status(self, text):
        lbl = getattr(self, '_sky_status_lbl', None)
        if lbl is not None:
            try:
                lbl.setText(text)
            except RuntimeError:
                self._sky_status_lbl = None

    def _sky_status_busy(self):
        """The '… n fetches running' line in the Sky Layers window."""
        lbl = getattr(self, '_sky_busy_lbl', None)
        if lbl is None:
            return
        n = sum(1 for t in self.__dict__.get('_sky_tasks', ()) if t.isRunning())
        try:
            lbl.setText(f'⏳ {n} request{"s" if n != 1 else ""} running…' if n else '')
        except RuntimeError:
            self._sky_busy_lbl = None

    def _sky_add_async(self, label, make, on_done=None, on_fail=None):
        """Build a layer off the GUI thread with `make(header, nx, ny)` (Qt-free)
        and add it on top of the stack (lower it with ▼, or fade it, to see the
        cube). Dropped if another cube is opened meanwhile. `on_done(layer)` /
        `on_fail(message)` let a browser report progress."""
        def fail(msg):
            self._sky_status(f'{label}: {msg}')
            if on_fail is not None:
                on_fail(msg)
        if FITS_DATA is None or FITS_HEADER is None or getattr(FITS_DATA, 'ndim', 0) != 3:
            fail('load a cube first')
            return None
        ny, nx = int(FITS_DATA.shape[-2]), int(FITS_DATA.shape[-1])
        header = FITS_HEADER.copy()
        cube_token = getattr(self, 'fits_path', None), id(FITS_DATA)
        self._sky_status(f'Fetching {label}…')

        def done(layer):
            if (getattr(self, 'fits_path', None), id(FITS_DATA)) != cube_token:
                if on_fail is not None:
                    on_fail('a different cube was opened meanwhile')
                return
            if layer.kind == 'catalog':        # adding it again replaces it
                for old in [l for l in self.sky.layers if l.kind == 'catalog'
                            and l.source.get('id') == layer.source.get('id')]:
                    self.sky.remove(old.id)
            self.sky.add(layer, where='top')   # newest on top, as in Aladin
            self._sky_selected = layer.id
            self._render_sky_layers()
            self._sky_refresh_rows()
            if layer.kind == 'catalog':
                self._sky_status(f'✓  {label}: {len(layer)} sources (from {layer.source.get("via")})'
                                 + (' — list cut short by the service' if layer.source.get('truncated') else ''))
            else:
                k = layer.source.get('oversample', 1.0)
                ny_l, nx_l = layer.data.shape[:2]
                self._sky_status(f'✓  {label}: {nx_l}×{ny_l} px'
                                 + (f', {k:g}× the cube resolution' if k > 1 else ', cube resolution')
                                 + (', colour' if layer.is_rgb else ''))
            if on_done is not None:
                on_done(layer)
        return self._sky_run(lambda: make(header, nx, ny), done, fail)

    def _add_hips_layer(self, hips_id, label, fmt=None, pixscale_arcsec=None, resolution=None,
                        on_done=None, on_fail=None):
        """Add an all-sky survey around the cube. resolution: 'native' (the
        survey's own pixels, up to 8x the cube's, ≤3000 px a side) or 'cube' (the
        cube's grid); default = the window's Resolution setting."""
        resolution = resolution or getattr(self, '_sky_resolution', 'native')
        return self._sky_add_async(
            label, lambda h, nx, ny: hcsky.make_survey_layer(
                h, nx, ny, hips_id, label, fmt=fmt, pixscale_arcsec=pixscale_arcsec,
                resolution=resolution), on_done, on_fail)

    def _add_local_fits(self):
        """Add a FITS image from disk (a cube is shown as white light)."""
        path, _ = QFileDialog.getOpenFileName(
            self, 'Add a FITS image as a sky layer', '',
            'FITS images (*.fits *.fit *.fts *.fits.gz *.fits.fz);;All files (*)')
        if path:
            res = getattr(self, '_sky_resolution', 'native')
            self._sky_add_async(os.path.basename(path),
                                lambda h, nx, ny: hcarch.local_fits_layer(path, h, nx, ny, res))

    def _show_archive_browser(self):
        """Observations of this field in MAST, ESO, IRSA, Chandra and HEASARC: one
        sortable list; double-click or Add fetches an image as a layer."""
        if FITS_DATA is None or FITS_HEADER is None or getattr(FITS_DATA, 'ndim', 0) != 3:
            self._sky_status('Load a cube first.')
            return
        if self._sky_show_page('archive_browser'):
            return
        existing = getattr(self, '_archive_dlg', None)
        if existing is not None and existing.isVisible() and existing.isWindow():
            existing.raise_()
            return
        dlg = QDialog(self)
        dlg.setWindowFlags(Qt.Tool | Qt.WindowStaysOnTopHint | Qt.CustomizeWindowHint |
                           Qt.WindowTitleHint | Qt.WindowCloseButtonHint)
        dlg.setModal(False)
        dlg.setWindowTitle('Archival images of this target')
        dlg.resize(ui_px(900), ui_px(580))
        lay = QVBoxLayout(dlg)

        # One toggle per archive: shows its search state, and hides / shows its rows.
        top = QHBoxLayout()
        boxes = {}
        for name in hcarch.ARCHIVES:
            cb = QCheckBox(f'{name} ⏳')
            cb.setChecked(True)
            cb.toggled.connect(lambda _on: apply_filter())
            boxes[name] = cb
            top.addWidget(cb)
        top.addStretch()
        again = QPushButton('Search again')
        again.setStyleSheet(self._SKY_BTN_QSS)
        top.addWidget(again)
        lay.addLayout(top)
        filt = QLineEdit()
        filt.setPlaceholderText('Filter: instrument, band, collection  (e.g. F814W, JWST, IRAC, MUSE)')
        lay.addWidget(filt)

        tree = QtWidgets.QTreeWidget()
        tree.setHeaderLabels(['Image', 'Archive', 'Band', 'Wavelength', 'Pixel', 'Exposure', 'Date', 'Download'])
        tree.setRootIsDecorated(False)
        tree.setUniformRowHeights(True)
        tree.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        hdr = tree.header()
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        tree.setSortingEnabled(True)
        tree.sortByColumn(3, Qt.AscendingOrder)
        lay.addWidget(tree, 1)

        prow = QHBoxLayout()
        prog = QtWidgets.QProgressBar()
        prog.setFixedHeight(ui_px(16))
        prog.hide()
        plbl = QLabel('Searching the archives (MAST and ESO take ~20 s)…')
        plbl.setWordWrap(True)
        prow.addWidget(prog, 1)
        prow.addWidget(plbl, 2)
        lay.addLayout(prow)
        bottom = QHBoxLayout()
        bottom.addStretch()
        add_btn = QPushButton('Add selected as layer')
        add_btn.setStyleSheet(self._SKY_BTN_QSS)
        add_btn.setEnabled(False)
        close_btn = QPushButton('Close')
        close_btn.clicked.connect(dlg.close)
        bottom.addWidget(add_btn)
        bottom.addWidget(close_btn)
        lay.addLayout(bottom)

        items = []                     # [(tree item, ArchiveImage)]
        MARK = {'fetching': ('⏳ ', '#fbbf24'), 'added': ('✓ ', '#4ade80'), 'failed': ('✗ ', '#f87171')}

        def mark(it, img, st):
            sym, colour = MARK[st]
            it.setText(0, sym + img.name)
            for c in range(tree.columnCount()):
                it.setForeground(c, QtGui.QBrush(QtGui.QColor(colour)))

        hidden = {}                    # (archive, survey) -> rows left out (they are HiPS surveys)

        def add_rows(images):
            """Add the pointed observations; return how many were added."""
            tree.setSortingEnabled(False)
            have = {l.source.get('id') for l in self.sky.sky_layers() if l.kind == 'image'}
            kept = 0
            for img in images:
                dup = hcarch.survey_duplicate(img)
                if dup is not None:    # already in "Browse all surveys covering this field"
                    hidden[(img.archive, dup)] = hidden.get((img.archive, dup), 0) + 1
                    continue
                kept += 1
                num = lambda v: float(v) if np.isfinite(v) else float('inf')
                size = ('partial' if img.how == 'range' else 'cutout' if img.how in ('hla', 'ps1')
                        else f'{img.size_mb:.1f} MB' if np.isfinite(img.size_mb) else '?')
                cols = [(img.name, img.name.lower()), (img.archive, img.archive), (img.band, img.band.lower()),
                        (hcsky.em_label(img.em_min, img.em_max), num(img.em_min)),
                        (f'{img.pixscale_arcsec:.3g}″' if np.isfinite(img.pixscale_arcsec) else '',
                         num(img.pixscale_arcsec)),
                        (f'{img.exptime:.0f} s' if np.isfinite(img.exptime) else '', num(img.exptime)),
                        (img.date, num(img.mjd)), (size, num(img.size_mb))]
                it = _SortItem([t for t, _k in cols])
                for c, (_t, key) in enumerate(cols):
                    it.setData(c, Qt.UserRole, key)
                it.setToolTip(0, '\n'.join(p for p in (img.title, img.obs_id) if p))
                tree.addTopLevelItem(it)
                items.append((it, img))
                if img.url in have:
                    mark(it, img, 'added')
            tree.setSortingEnabled(True)
            apply_filter()
            return kept

        def apply_filter(_t=None):
            toks = filt.text().lower().split()
            for it, img in items:
                hay = f'{img.name} {img.archive} {img.title} {img.obs_id}'.lower()
                it.setHidden(not (boxes[img.archive].isChecked() and all(t in hay for t in toks)))
        filt.textChanged.connect(apply_filter)

        searching = set()

        def finished(name, n=None, err=''):
            searching.discard(name)
            boxes[name].setText(f'{name} ({n})' if n is not None else f'{name} ✗')
            boxes[name].setToolTip(err or f'{n} images cover this field')
            if not searching:
                again.setEnabled(True)
                bad = [k for k, b in boxes.items() if b.text().endswith('✗')]
                per = {}
                for (_a, k), n in hidden.items():
                    per[k] = per.get(k, 0) + n
                skipped = ', '.join(f'{k} ({n})' for k, n in sorted(per.items()))
                plbl.setText(f'{len(items)} images cover this field. Double-click to add; click a column '
                             f'header to sort.'
                             + (f'  Survey images left out — they are under "Browse all surveys": '
                                f'{skipped}.' if skipped else '')
                             + (f'  No answer from {", ".join(bad)} — try "Search again".' if bad else ''))

        def search(names):
            again.setEnabled(False)
            for name in names:
                searching.add(name)
                boxes[name].setText(f'{name} ⏳')
                self._sky_run(lambda f=hcarch.ARCHIVES[name]: f(*cone),
                              lambda r, n=name: finished(n, add_rows(r)),
                              lambda m, n=name: finished(n, None, m))

        def search_again():
            failed = [k for k, b in boxes.items() if b.text().endswith('✗')]
            names = failed or list(boxes)      # only what failed; otherwise everything
            for it, img in [p for p in items if p[1].archive in names]:
                tree.takeTopLevelItem(tree.indexOfTopLevelItem(it))
                items.remove((it, img))
            for k in [k for k in hidden if k[0] in names]:   # recounted from the fresh answers
                del hidden[k]
            search(names)
        again.clicked.connect(search_again)

        batch = {'n': 0, 'ok': 0, 'bad': 0}
        bytes_now = {}                 # written by worker threads, read by the timer

        def one_done(it, img, ok, msg=''):
            batch['ok' if ok else 'bad'] += 1
            bytes_now.pop(img.url, None)
            mark(it, img, 'added' if ok else 'failed')
            if not ok:
                it.setToolTip(0, msg)
            n = batch['ok'] + batch['bad']
            prog.setValue(n)
            if n == batch['n']:
                timer.stop()
                plbl.setText(f'{"✓ " if batch["ok"] else ""}Finished — added {batch["ok"]} of {batch["n"]}'
                             + (f'. Last problem: {msg}' if batch['bad'] and msg else
                                f', {batch["bad"]} failed (hover it for why)' if batch['bad'] else '') + '.')

        def tick():
            got = sum(v[0] for v in list(bytes_now.values()))
            left = batch['n'] - batch['ok'] - batch['bad']
            plbl.setText(f'Fetching {left} image{"s" if left != 1 else ""}…'
                         + (f'  {got / 1e6:.0f} MB downloaded' if got else ''))
        timer = QTimer(dlg)
        timer.timeout.connect(tick)

        def add(pairs):
            big = [img for _it, img in pairs if img.how in ('direct', 'datalink')
                   and np.isfinite(img.size_mb) and img.size_mb > hcarch.BIG_DOWNLOAD_MB]
            if big and QMessageBox.question(
                    dlg, 'Large download',
                    f'{len(big)} of these must be downloaded whole '
                    f'({sum(i.size_mb for i in big):.0f} MB). Continue?') != QMessageBox.Yes:
                pairs = [p for p in pairs if p[1] not in big]
            if not pairs:
                return
            if batch['ok'] + batch['bad'] >= batch['n']:
                batch.update(n=0, ok=0, bad=0)
            batch['n'] += len(pairs)
            prog.setRange(0, batch['n'])
            prog.setValue(batch['ok'] + batch['bad'])
            prog.setFormat('%v / %m')
            prog.show()
            res = getattr(self, '_sky_resolution', 'native')
            for it, img in pairs:
                mark(it, img, 'fetching')
                self._sky_add_async(
                    img.name,
                    lambda h, nx, ny, img=img: hcarch.archive_layer(
                        img, h, nx, ny, res,
                        progress=lambda got, tot, u=img.url: bytes_now.__setitem__(u, (got, tot))),
                    lambda _l, it=it, img=img: one_done(it, img, True),
                    lambda m, it=it, img=img: one_done(it, img, False, m))
            tick()
            timer.start(400)

        def selected():
            sel = {id(i) for i in tree.selectedItems()}
            return [(it, img) for it, img in items if id(it) in sel]

        def selection_changed():
            n = len(selected())
            add_btn.setEnabled(n > 0)
            add_btn.setText(f'Add {n} selected as layers' if n > 1 else 'Add selected as layer')
        tree.itemSelectionChanged.connect(selection_changed)
        add_btn.clicked.connect(lambda: add(selected()))
        tree.itemDoubleClicked.connect(lambda it, _c: add([p for p in items if p[0] is it]))

        try:
            cone = self._sky_cube_cone()
        except Exception as e:
            plbl.setText(f'Cannot read the cube WCS: {e}')
            cone = None
        self._archive_dlg = dlg
        if not self._sky_embed_browser('archive_browser', dlg, 'Archival images of this target'):
            dlg.show()
            dlg.raise_()
        if cone is not None:
            search(list(boxes))

    def _sky_cube_token(self):
        return getattr(self, 'fits_path', None), id(FITS_DATA)

    def _sky_stack_alive(self):
        st = getattr(self, '_sky_stack', None)
        if st is None or not self.tool_host.is_open('sky'):
            return None
        try:
            st.count()
        except RuntimeError:                 # the panel was closed and deleted
            self._sky_stack = None
            return None
        return st

    def _sky_show_page(self, key):
        """Bring an existing browser page of the Sky Layers panel to the front.

        False when there is none, or when it was built for another cube (it is
        then discarded so the caller rebuilds it)."""
        st = self._sky_stack_alive()
        pages = getattr(self, '_sky_pages', {})
        if st is None or key not in pages:
            return False
        page, dlg, token = pages[key]
        if token != self._sky_cube_token():
            pages.pop(key, None)
            try:
                dlg.finished.disconnect()
            except Exception:
                pass
            dlg.reject()                     # its own clean-up (e.g. stop counting)
            st.removeWidget(page)
            page.deleteLater()
            return False
        st.setCurrentWidget(page)
        self.tool_host.bring_front('sky')
        return True

    def _sky_embed_browser(self, key, dlg, title):
        """Show a browser as a page of the Sky Layers panel, under a
        '← Back to Sky Layers' button. The page stays alive when the user goes
        back (searches and counts keep running; reopening shows it again); the
        browser's own Close button also goes back. Returns False when the Sky
        Layers panel is not open, so the caller shows a window as before."""
        st = self._sky_stack_alive()
        if st is None:
            return False
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 0, 0, 0)
        head = QHBoxLayout()
        back = QPushButton('←  Back to Sky Layers')
        back.setFixedHeight(ui_px(26))
        back.setStyleSheet(self._SKY_BTN_QSS)
        head.addWidget(back)
        head.addWidget(QLabel(f'<b>{title}</b>'), 1)
        v.addLayout(head)
        dlg.setWindowFlags(Qt.Widget)
        v.addWidget(dlg, 1)
        dlg.setVisible(True)
        st.addWidget(page)
        st.setCurrentWidget(page)
        self._sky_pages[key] = (page, dlg, self._sky_cube_token())

        def _back(*_):
            try:
                st.setCurrentIndex(0)
                dlg.setVisible(True)         # Close hid it; keep the page usable
            except RuntimeError:
                pass
        back.clicked.connect(_back)
        dlg.finished.connect(_back)
        self.tool_host.bring_front('sky')
        return True

    def _sky_cube_cone(self):
        """(ra, dec, radius_deg) of the circle around the cube's field."""
        ny, nx = int(FITS_DATA.shape[-2]), int(FITS_DATA.shape[-1])
        w = hcsky.cube_celestial_wcs(FITS_HEADER, nx, ny)
        c = w.pixel_to_world((nx - 1) / 2.0, (ny - 1) / 2.0)
        corners = w.pixel_to_world([-0.5, nx - 0.5, -0.5, nx - 0.5], [-0.5, -0.5, ny - 0.5, ny - 0.5])
        r = float(np.max(c.separation(corners).deg))
        return float(c.icrs.ra.deg), float(c.icrs.dec.deg), max(r, 1.0 / 3600)

    # ── catalogs (markers, hover, table) ─────────────────────────────────────
    # No 'Square': on the cube a square marker is indistinguishable from the
    # spaxel cursor. Layers saved with one are drawn as circles.
    _SKY_MARKERS = {'Circle': 'o', 'Diamond': 'D', 'Star': '*', 'Triangle up': '^',
                    'Triangle down': 'v', 'Pentagon': 'p', 'Hexagon': 'h', 'Plus': 'P', 'Cross': 'X'}

    def _sky_catalog_xy(self, layer):
        """Marker positions as drawn: registration shifts, then rotate / flip."""
        return hcsky.view_points(layer.x + self.sky.dx + layer.dx,
                                 layer.y + self.sky.dy + layer.dy, self._sky_view())

    def _sky_draw_catalog(self, ax, layer, z):
        if layer.marker in ('s', 'square'):        # old sessions: see _SKY_MARKERS
            layer.marker = 'o'
        x, y = self._sky_catalog_xy(layer)
        art = ax.scatter(x, y, s=layer.size ** 2, marker=layer.marker, facecolors='none',
                         edgecolors=layer.color, linewidths=1.3, alpha=float(layer.opacity), zorder=z)
        art.set_visible(bool(layer.visible))
        art.set_in_layout(False)
        self._sky_artists.append(art)
        self._sky_artist_by_id[layer.id] = art
        if layer.labels and layer.visible:
            for i in range(min(len(layer), 200)):
                t = ax.annotate(layer.label(i), (x[i], y[i]), xytext=(layer.size * 0.6, layer.size * 0.4),
                                textcoords='offset points', color=layer.color, fontsize=ui_fs(7),
                                alpha=float(layer.opacity), zorder=z, clip_on=True, annotation_clip=True)
                t.set_in_layout(False)
                self._sky_artists.append(t)

    def _sky_catalog_hits(self, event):
        """[(layer, row)] under the cursor, topmost catalog first, nearest source first."""
        ax = getattr(self, 'ax', None)
        if ax is None or event.inaxes is not ax or event.x is None:
            return []
        hits = []
        for layer in reversed(self.sky.layers):
            if layer.kind != 'catalog' or not layer.visible or not len(layer):
                continue
            p = ax.transData.transform(np.column_stack(self._sky_catalog_xy(layer)))
            d = np.hypot(p[:, 0] - event.x, p[:, 1] - event.y)
            tol = max(5.0, layer.size * self.canvas.figure.dpi / 72.0 * 0.6)
            hits += [(layer, int(i)) for i in np.argsort(d) if d[i] <= tol]
        return hits

    def _sky_catalog_hover(self, event):
        """Tooltip for the catalog sources under the cursor."""
        if getattr(self, '_bc_drag_active', False):
            return
        hits = self._sky_catalog_hits(event)
        key = tuple((l.id, i) for l, i in hits)
        if key == getattr(self, '_sky_hover_key', ()):
            return
        self._sky_hover_key = key
        if not hits:
            QtWidgets.QToolTip.hideText()
            return
        text = '\n\n'.join(f'{l.name} — {l.summary(i)}' for l, i in hits[:5])
        if len(hits) > 5:
            text += f'\n\n+{len(hits) - 5} more here'
        QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), text, self.canvas)

    def _sky_catalog_press(self, event):
        self._sky_press_xy = (event.x, event.y) if event.button == 1 else None

    def _sky_catalog_click(self, event):
        """A click (not a drag) on a marker opens its row in the catalog table."""
        p0, self._sky_press_xy = getattr(self, '_sky_press_xy', None), None
        if event.button != 1 or p0 is None or np.hypot(event.x - p0[0], event.y - p0[1]) > 4:
            return
        hits = self._sky_catalog_hits(event)
        if hits:
            self._show_catalog_table(*hits[0])

    def _sky_set_ring(self, layer=None, row=None):
        """Ring the source selected in the table (blitted, like the spaxel box)."""
        self._sky_ring_at = None if layer is None else (layer.id, row)
        self._sky_draw_ring()
        self._cube_blit_overlays()

    def _sky_draw_ring(self):
        old, self._sky_ring = getattr(self, '_sky_ring', None), None
        if old is not None:
            try:
                old.remove()
            except Exception:
                pass
        layer = self.sky.get((getattr(self, '_sky_ring_at', None) or (None,))[0])
        if layer is None or layer.kind != 'catalog' or not layer.visible or getattr(self, 'ax', None) is None:
            return
        x, y = self._sky_catalog_xy(layer)
        row = self._sky_ring_at[1]
        ring = Line2D([x[row]], [y[row]], marker='o', markersize=layer.size + 9, ls='none',
                                       markerfacecolor='none', markeredgecolor='white',
                                       markeredgewidth=2.2, zorder=5)
        ring.set_animated(True)
        ring.set_in_layout(False)
        self.ax.add_artist(ring)
        self._sky_ring = ring

    def _show_catalog_table(self, layer=None, row=None):
        """Every source of one catalog; the selected row is ringed on the cube and
        shown in full on the right."""
        cats = [l for l in self.sky.layers if l.kind == 'catalog']
        if not cats:
            return
        ui = getattr(self, '_cat_table', None)
        if ui is None:
            dlg = QDialog(self)
            dlg.setWindowFlags(Qt.Tool | Qt.WindowStaysOnTopHint | Qt.CustomizeWindowHint |
                               Qt.WindowTitleHint | Qt.WindowCloseButtonHint)
            dlg.setModal(False)
            dlg.setAttribute(Qt.WA_ShowWithoutActivating, True)
            dlg.setWindowTitle('Catalog sources')
            dlg.resize(ui_px(860), ui_px(440))
            lay = QVBoxLayout(dlg)
            top = QHBoxLayout()
            combo = QComboBox()
            combo.setStyleSheet(self._SKY_COMBO_QSS)
            combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
            top.addWidget(QLabel('Catalog:'))
            top.addWidget(combo, 1)
            csv_btn = QPushButton('Export CSV…')
            csv_btn.setStyleSheet(self._SKY_BTN_QSS)
            csv_btn.setToolTip('Every source and every column of this catalog')
            top.addWidget(csv_btn)
            lay.addLayout(top)
            split = QSplitter(Qt.Horizontal)
            split.setChildrenCollapsible(False)
            tree, detail = QtWidgets.QTreeWidget(), QtWidgets.QTreeWidget()
            tree.setRootIsDecorated(False)
            tree.setUniformRowHeights(True)
            detail.setRootIsDecorated(False)
            detail.setHeaderLabels(['Column', 'Value'])
            split.addWidget(tree)
            split.addWidget(detail)
            split.setSizes([ui_px(540), ui_px(300)])
            lay.addWidget(split, 1)
            ui = self._cat_table = dict(dlg=dlg, combo=combo, tree=tree, detail=detail, layer=None)

            def select_row():
                detail.clear()
                lyr, it = self.sky.get(ui['layer']), tree.currentItem()
                if lyr is None or it is None:
                    return
                i = it.data(0, Qt.UserRole + 1)
                for c in lyr.table.columns:
                    v = lyr.table[c].iloc[i]
                    if not hcsky.blank(v):
                        detail.addTopLevelItem(QtWidgets.QTreeWidgetItem([str(c), str(v)]))
                detail.resizeColumnToContents(0)
                self._sky_set_ring(lyr, i)
            tree.currentItemChanged.connect(lambda *_: select_row())
            combo.activated.connect(lambda _i: self._fill_catalog_table(combo.currentData()))
            csv_btn.clicked.connect(lambda: self._export_catalog_csv(self.sky.get(ui['layer'])))
            dlg.finished.connect(lambda _r: self._sky_set_ring())
        self._fill_catalog_table((layer or self.sky.get(getattr(self, '_sky_selected', None)) or cats[-1]).id, row)
        if not self.tool_host.is_open('catalog'):     # _fill may have closed it
            if ui['layer'] is not None:
                self.tool_host.adopt('catalog', ui['dlg'], 'Catalog sources')
        else:
            self.tool_host.bring_front('catalog')

    def _fill_catalog_table(self, layer_id, row=None):
        """(Re)build the table window for one catalog and select `row`."""
        ui = self._cat_table
        cats = [l for l in reversed(self.sky.layers) if l.kind == 'catalog']
        layer = next((l for l in cats if l.id == layer_id), cats[0] if cats else None)
        combo, tree = ui['combo'], ui['tree']
        combo.clear()
        for l in cats:
            combo.addItem(f'{l.name}  ({len(l)})', l.id)
        if layer is None:
            ui['layer'] = None
            tree.clear()
            ui['detail'].clear()
            ui['dlg'].close()
            return
        combo.setCurrentIndex(cats.index(layer))
        if ui['layer'] != layer.id or tree.topLevelItemCount() != len(layer):
            ui['layer'] = layer.id
            tree.blockSignals(True)
            tree.setSortingEnabled(False)
            tree.clear()
            ui['detail'].clear()
            tree.setHeaderLabels(['Source', 'RA', 'Dec'] + [str(c) for c in layer.info])
            for i in range(len(layer)):
                vals = [layer.label(i), float(layer.ra[i]), float(layer.dec[i])]
                vals += [layer.table[c].iloc[i] for c in layer.info]
                text, keys = [], []
                for c, v in enumerate(vals):
                    missing = hcsky.blank(v)
                    num = not missing and isinstance(v, (int, float, np.number))
                    text.append('' if missing else f'{v:.6f}' if c in (1, 2) else f'{v:.5g}' if
                                isinstance(v, (float, np.floating)) else str(v))
                    numeric_col = c > 2 and pd.api.types.is_numeric_dtype(layer.table[layer.info[c - 3]])
                    keys.append(float(v) if num else float('inf') if missing and numeric_col
                                else text[-1].lower())
                it = _SortItem(text)
                for c, k in enumerate(keys):
                    it.setData(c, Qt.UserRole, k)
                it.setData(0, Qt.UserRole + 1, i)
                tree.addTopLevelItem(it)
            tree.setSortingEnabled(True)
            tree.blockSignals(False)
            for c in range(tree.columnCount()):
                tree.resizeColumnToContents(c)
        if row is not None:
            it = next(tree.topLevelItem(k) for k in range(tree.topLevelItemCount())
                      if tree.topLevelItem(k).data(0, Qt.UserRole + 1) == row)
            tree.setCurrentItem(it)
            tree.scrollToItem(it)

    def _export_catalog_csv(self, layer):
        if layer is None:
            return
        base = re.sub(r'[^\w.-]+', '_', layer.name).strip('_')
        path, _ = QFileDialog.getSaveFileName(self, 'Export catalog', base + '.csv', 'CSV (*.csv)')
        if not path:
            return
        out = layer.table.copy()
        for name, v in (('cube_y', layer.y), ('cube_x', layer.x), ('dec_deg', layer.dec), ('ra_deg', layer.ra)):
            out.insert(0, name, v, allow_duplicates=True)
        try:
            out.to_csv(path, index=False)
            self._sky_status(f'✓  Saved {len(out)} sources to {os.path.basename(path)}')
        except OSError as e:
            QMessageBox.warning(self, 'Export catalog', str(e))

    def _show_catalog_browser(self):
        """Well-known catalogs first, then every VizieR table covering the field,
        most used first. Double-click or Add draws the sources on the cube."""
        if FITS_DATA is None or FITS_HEADER is None or getattr(FITS_DATA, 'ndim', 0) != 3:
            self._sky_status('Load a cube first.')
            return
        if self._sky_show_page('catalog_browser'):
            return
        existing = getattr(self, '_catalog_dlg', None)
        if existing is not None and existing.isVisible() and existing.isWindow():
            existing.raise_()
            return
        dlg = QDialog(self)
        dlg.setWindowFlags(Qt.Tool | Qt.WindowStaysOnTopHint | Qt.CustomizeWindowHint |
                           Qt.WindowTitleHint | Qt.WindowCloseButtonHint)
        dlg.setModal(False)
        dlg.setWindowTitle('Catalogs covering this field')
        dlg.resize(ui_px(820), ui_px(560))
        lay = QVBoxLayout(dlg)
        top = QHBoxLayout()
        filt = QLineEdit()
        filt.setPlaceholderText('Filter: name, author, band  (e.g. Gaia, AGN, redshift, X-ray)')
        wide = QCheckBox('Include the surroundings (3× the field)')
        wide.setToolTip('Off: only sources inside the cube\'s own field.\n'
                        'On: also around it, as far as the image layers reach — useful for finding '
                        'stars to check alignment.')
        top.addWidget(filt, 1)
        top.addWidget(wide)
        lay.addLayout(top)
        tree = QtWidgets.QTreeWidget()
        tree.setHeaderLabels(['Catalog', 'Band', 'Sources on the sky', 'Popularity', 'In cube FOV'])
        tree.headerItem().setToolTip(4, 'Sources of this catalog inside the cube\'s field of view '
                                        '(the same area Add draws), counted in the background for '
                                        'every catalog so the list can be sorted by it.')
        tree.setRootIsDecorated(False)
        tree.setUniformRowHeights(True)
        tree.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        hdr = tree.header()
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        tree.setSortingEnabled(True)
        tree.sortByColumn(3, Qt.DescendingOrder)
        lay.addWidget(tree, 1)
        info = QLabel('Loading the full list of tables…')
        info.setWordWrap(True)
        lay.addWidget(info)
        count_lbl = QLabel('')
        count_lbl.setStyleSheet('color:#94a3b8;')
        lay.addWidget(count_lbl)
        bottom = QHBoxLayout()
        bottom.addStretch()
        add_btn = QPushButton('Add selected')
        add_btn.setStyleSheet(self._SKY_BTN_QSS)
        add_btn.setEnabled(False)
        close_btn = QPushButton('Close')
        close_btn.clicked.connect(dlg.close)
        bottom.addWidget(add_btn)
        bottom.addWidget(close_btn)
        lay.addLayout(bottom)
        items = []                                  # [(tree item, Catalog)]
        added_ids = set()                           # catalogs drawn as layers (✓)

        # ── live counts: sources of every catalog inside the cube FOV ─────
        # Counted in a thread pool off the GUI thread and cached per field, so
        # the "In cube FOV" column fills in for the whole list and sorts.
        # VizieR answers in a few seconds per table; 8 at a time is polite.
        import concurrent.futures as _cf
        _ny, _nx = int(FITS_DATA.shape[-2]), int(FITS_DATA.shape[-1])
        _hdr = FITS_HEADER.copy()
        relay = _Relay(dlg)
        cstate = {'gen': 0, 'pool': None, 'key': None, 'cache': {},
                  'todo': 0, 'done': 0, 'unsaved': 0}

        def _count_reset():
            if cstate['pool'] is not None:
                cstate['pool'].shutdown(wait=False, cancel_futures=True)
            cstate['gen'] += 1
            cstate['pool'] = _cf.ThreadPoolExecutor(max_workers=8)
            cstate['todo'] = cstate['done'] = 0
            try:
                cstate['key'] = hccat.field_key(_hdr, _nx, _ny, wide.isChecked())
                cstate['cache'] = hccat.load_counts(cstate['key'])
            except Exception:
                cstate['key'], cstate['cache'] = None, {}

        def show_count(it, c, n, trunc):
            if c.id in added_ids:
                return                               # the ✓ of the drawn layer wins
            if n is None:
                mark(it, '✗', '#f87171', -1, 'No catalog service answered for this table.')
            elif n == 0:
                mark(it, '0', '#94a3b8', 0)
            else:
                mark(it, f'{n:,}' + ('+' if trunc else ''), '#e2e8f0', n,
                     f'{n:,} sources inside the cube FOV'
                     + (f' (query capped at {hccat.MAX_ROWS:,} rows)' if trunc else ''))

        def _progress():
            if cstate['todo'] and cstate['done'] < cstate['todo']:
                count_lbl.setText(f'Counting sources in the cube FOV: {cstate["done"]} of '
                                  f'{cstate["todo"]} catalogs… (sort by "In cube FOV" any time)')
            elif cstate['todo']:
                count_lbl.setText(f'Counted sources in the cube FOV for {cstate["todo"]} catalogs.')
            if cstate['key'] and (cstate['unsaved'] >= 25 or cstate['done'] >= cstate['todo']):
                hccat.save_counts(cstate['key'], cstate['cache'])
                cstate['unsaved'] = 0

        def _got(msg):
            gen, it, c, n, trunc = msg
            if gen != cstate['gen']:
                return                               # superseded (e.g. FOV toggle)
            cstate['done'] += 1
            if n is not None:
                cstate['cache'][c.id] = [n, trunc]
                cstate['unsaved'] += 1
            try:
                show_count(it, c, n, trunc)
                _progress()
            except RuntimeError:
                pass
        relay.got.connect(_got)

        def count(pairs):
            gen = cstate['gen']
            for it, c in pairs:
                hit = cstate['cache'].get(c.id)
                if hit is not None:
                    show_count(it, c, int(hit[0]), bool(hit[1]))
                    continue
                if c.id not in added_ids:
                    mark(it, '…', '#64748b', -0.5, 'Counting…')
                cstate['todo'] += 1

                def job(it=it, c=c, gen=gen, w=wide.isChecked()):
                    if gen != cstate['gen']:
                        return
                    try:
                        n, trunc, _via = hccat.count_in_field(c, _hdr, _nx, _ny, w)
                    except hccat.NoSources:
                        n, trunc = 0, False
                    except Exception:
                        n, trunc = None, False
                    relay.got.emit((gen, it, c, n, trunc))
                cstate['pool'].submit(job)
            _progress()

        def _recount(*_):
            _count_reset()
            for it, c in items:
                if c.id not in added_ids:
                    mark(it, '', '#94a3b8', -2)
            count(list(items))

        _count_reset()
        dlg.destroyed.connect(lambda *_: cstate['pool'] and cstate['pool'].shutdown(
            wait=False, cancel_futures=True))

        def add_rows(cats, preset):
            have = {l.source.get('id'): len(l) for l in self.sky.layers if l.kind == 'catalog'}
            tree.setSortingEnabled(False)
            for n, c in enumerate(cats):
                cols = [(c.title, c.title.lower()), (c.band, c.band.lower()),
                        (f'{c.rows:,.0f}' if np.isfinite(c.rows) else '', c.rows if np.isfinite(c.rows) else float('inf')),
                        ('★ common' if preset else f'{c.popularity:.0f}', 1e6 - n if preset else float(c.popularity)),
                        ('', -2.0)]
                it = _SortItem([t for t, _k in cols])
                for k, (_t, key) in enumerate(cols):
                    it.setData(k, Qt.UserRole, key)
                it.setToolTip(0, f'{c.title}\n{c.id}\n{c.description}')
                tree.addTopLevelItem(it)
                items.append((it, c))
                if c.id in have:
                    mark(it, f'✓ {have[c.id]}', '#4ade80', have[c.id])
                    added_ids.add(c.id)
            tree.setSortingEnabled(True)
            apply_filter()
            count([(it, c) for it, c in items[-len(cats):]] if cats else [])

        def mark(it, text, colour, key=-1.0, tip=''):
            it.setText(4, text)
            it.setData(4, Qt.UserRole, float(key))
            it.setForeground(4, QtGui.QBrush(QtGui.QColor(colour)))
            it.setToolTip(4, tip)

        def apply_filter(_t=None):
            toks = filt.text().lower().split()
            for it, c in items:
                hay = f'{c.title} {c.band} {c.id} {c.description}'.lower()
                it.setHidden(not all(t in hay for t in toks))
        filt.textChanged.connect(apply_filter)

        def failed(it, c, msg):
            if 'NoSources' in msg:
                added_ids.discard(c.id)
                mark(it, '0', '#94a3b8', 0, msg.partition(': ')[2])
                info.setText(f'{c.title}: {msg.partition(": ")[2]}.')
            else:
                mark(it, '✗ no answer', '#f87171', -1, msg)
                info.setText(f'{c.title}: {msg}')

        def added(it, c, layer):
            added_ids.add(c.id)
            mark(it, f'✓ {len(layer)}', '#4ade80', len(layer))
            info.setText(f'✓ {c.title}: {len(layer)} source{"s" if len(layer) != 1 else ""} drawn. Hover a marker for a '
                         'summary, click it for the full entry.')

        def add(pairs):
            for it, c in pairs:
                mark(it, '⏳', '#fbbf24')
                self._sky_add_async(
                    c.title, lambda h, nx, ny, c=c, w=wide.isChecked(): hccat.catalog_layer(c, h, nx, ny, w),
                    lambda l, it=it, c=c: added(it, c, l), lambda m, it=it, c=c: failed(it, c, m))

        def selected():
            return [(it, c) for it, c in items if it.isSelected()]
        tree.itemSelectionChanged.connect(lambda: add_btn.setEnabled(bool(tree.selectedItems())))
        add_btn.clicked.connect(lambda: add(selected()))
        tree.itemDoubleClicked.connect(lambda it, _c: add([p for p in items if p[0] is it]))

        wide.toggled.connect(_recount)
        add_rows(hccat.PRESETS, True)
        self._catalog_dlg = dlg
        if not self._sky_embed_browser('catalog_browser', dlg, 'Catalog sources in this field'):
            dlg.show()
            dlg.raise_()

        def listed(cats):
            add_rows(cats, False)
            info.setText(f'{len(hccat.PRESETS)} common catalogs (★) and {len(cats)} VizieR tables cover this field. '
                         'Double-click to add; click a column header to sort.')
        try:
            cone = self._sky_cube_cone()
        except Exception as e:
            info.setText(f'Cannot read the cube WCS: {e}')
            return
        self._sky_run(lambda: hccat.discover_catalogs(*cone), listed,
                      lambda m: info.setText(f'The common catalogs are ready; the full list did not load ({m}).'))

    def _show_survey_browser(self):
        """Aladin-style browser of every image survey covering the cube's field
        (CDS MocServer). Grouped by regime → collection, or a flat list sortable
        by name / regime / band / pixel scale (click a column header; the
        'Flat list' toggle goes back to the groups). Double-click or Add; each
        fetch is shown in the list and on the progress bar."""
        if FITS_DATA is None or FITS_HEADER is None or getattr(FITS_DATA, 'ndim', 0) != 3:
            self._sky_status('Load a cube first.')
            return
        if self._sky_show_page('survey_browser'):
            return
        existing = getattr(self, '_survey_dlg', None)
        if existing is not None and existing.isVisible() and existing.isWindow():
            existing.raise_()
            return
        dlg = QDialog(self)
        dlg.setWindowFlags(Qt.Tool | Qt.WindowStaysOnTopHint | Qt.CustomizeWindowHint |
                           Qt.WindowTitleHint | Qt.WindowCloseButtonHint)
        dlg.setModal(False)
        dlg.setWindowTitle('Image Surveys covering this field')
        dlg.resize(ui_px(820), ui_px(600))
        lay = QVBoxLayout(dlg)

        top = QHBoxLayout()
        filt = QLineEdit()
        filt.setPlaceholderText('Filter: name, ID, collection, band  (e.g. HST, WISE, 2MASS, radio)')
        top.addWidget(filt, 1)
        flat_btn = QPushButton('☰  Flat list (sortable)')
        flat_btn.setCheckable(True)
        flat_btn.setToolTip('Show every survey in one list, sortable by any column.\n'
                            'Untick to go back to the regime / collection groups.')
        expand_btn = QPushButton('Expand all')
        collapse_btn = QPushButton('Collapse all')
        for b in (flat_btn, expand_btn, collapse_btn):
            b.setStyleSheet(self._SKY_BTN_QSS)
            top.addWidget(b)
        lay.addLayout(top)

        status = QLabel('Searching the CDS MocServer for surveys covering the cube…')
        status.setWordWrap(True)
        lay.addWidget(status)

        split = QtWidgets.QSplitter(Qt.Horizontal)
        tree = QtWidgets.QTreeWidget()
        tree.setColumnCount(4)
        tree.setHeaderLabels(['Survey', 'Regime', 'Band', 'Pixel'])
        tree.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        tree.setUniformRowHeights(True)
        tree.setStyleSheet(_tree_branch_qss())        # legible ▸/▾ on the dark theme
        hdr = tree.header()
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for c in (1, 2, 3):
            hdr.setSectionResizeMode(c, QtWidgets.QHeaderView.ResizeToContents)
        hdr.setSectionsClickable(True)
        hdr.setToolTip('Click a column to sort by it (switches to the flat list)')
        details = QtWidgets.QTextBrowser()
        details.setOpenExternalLinks(True)
        split.addWidget(tree)
        split.addWidget(details)
        split.setSizes([ui_px(540), ui_px(280)])
        lay.addWidget(split, 1)

        prog_row = QHBoxLayout()
        prog = QtWidgets.QProgressBar()
        prog.setTextVisible(True)
        prog.setFixedHeight(ui_px(16))
        prog.hide()
        prog_lbl = QLabel('')
        prog_lbl.setWordWrap(True)
        prog_row.addWidget(prog, 1)
        prog_row.addWidget(prog_lbl, 2)
        lay.addLayout(prog_row)

        bottom = QHBoxLayout()
        res_combo = QComboBox()
        res_combo.addItems(['Native resolution (sharp)', 'Cube pixel grid (fast, small)'])
        res_combo.setCurrentIndex(0 if getattr(self, '_sky_resolution', 'native') == 'native' else 1)
        res_combo.setStyleSheet(self._SKY_COMBO_QSS)
        add_btn = QPushButton('Add selected as layer(s)')
        add_btn.setStyleSheet(self._SKY_BTN_QSS)
        add_btn.setEnabled(False)
        close_btn = QPushButton('Close')
        close_btn.clicked.connect(dlg.close)
        bottom.addWidget(QLabel('Fetch at:'))
        bottom.addWidget(res_combo)
        bottom.addStretch()
        bottom.addWidget(add_btn)
        bottom.addWidget(close_btn)
        lay.addLayout(bottom)

        state = {'surveys': [], 'flat': False}
        surveys_by_item = {}
        # Per survey: 'fetching' | 'added' | 'failed'. Surveys already in the stack
        # start as 'added'.
        fetch_state = {l.source.get('id'): 'added' for l in self.sky.sky_layers()
                       if l.kind == 'image' and l.source.get('kind') == 'hips'}
        _MARK = {'fetching': ('⏳ ', '#fbbf24'), 'added': ('✓ ', '#4ade80'), 'failed': ('✗ ', '#f87171')}
        _regime_rank = {r: i for i, r in enumerate(hcsky.REGIMES)}

        def decorate(item, s):
            mark, colour = _MARK.get(fetch_state.get(s.id), ('', None))
            item.setText(0, mark + s.title)
            brush = QtGui.QBrush(QtGui.QColor(colour)) if colour else QtGui.QBrush()
            for c in range(4):
                item.setForeground(c, brush)

        def leaf(s):
            pix = f'{s.pixscale_arcsec:.3g}″' if np.isfinite(s.pixscale_arcsec) else ''
            it = _SortItem([s.title, s.regime, s.band, pix])
            it.setToolTip(0, f'{s.title}\n{s.id}\n{"colour (PNG/JPEG)" if s.is_colour else "FITS data"}')
            big = float('inf')
            it.setData(0, Qt.UserRole, s.title.lower())
            it.setData(1, Qt.UserRole, (_regime_rank.get(s.regime, 99), s.group.lower()))
            it.setData(2, Qt.UserRole, float(s.em_min) if np.isfinite(s.em_min) else big)
            it.setData(3, Qt.UserRole, float(s.pixscale_arcsec) if np.isfinite(s.pixscale_arcsec) else big)
            surveys_by_item[id(it)] = s
            decorate(it, s)
            return it

        def populate():
            tree.setSortingEnabled(False)
            tree.clear()
            surveys_by_item.clear()
            surveys = state['surveys']
            tree.setColumnHidden(1, not state['flat'])
            tree.setRootIsDecorated(not state['flat'])
            if state['flat']:
                for s in surveys:
                    tree.addTopLevelItem(leaf(s))
                tree.setSortingEnabled(True)
                tree.sortByColumn(max(tree.sortColumn(), 0), tree.header().sortIndicatorOrder())
            else:
                for regime, groups in hcsky.group_surveys(surveys).items():
                    n = sum(len(v) for v in groups.values())
                    r_item = QtWidgets.QTreeWidgetItem([f'{regime}  ({n})', '', '', ''])
                    tree.addTopLevelItem(r_item)
                    for group, items in groups.items():
                        parent = r_item
                        if len(groups) > 1 or len(items) > 1:
                            parent = QtWidgets.QTreeWidgetItem([f'{group}  ({len(items)})', '', '', ''])
                            r_item.addChild(parent)
                        for s in items:
                            parent.addChild(leaf(s))
            expand_btn.setEnabled(not state['flat'])
            collapse_btn.setEnabled(not state['flat'])
            apply_filter(filt.text())

        def apply_filter(text):
            text = text.strip().lower()

            def walk(item):
                s = surveys_by_item.get(id(item))
                if s is not None:
                    hay = f'{s.title} {s.id} {s.group} {s.regime} {s.band}'.lower()
                    show = not text or all(tok in hay for tok in text.split())
                else:
                    show = False
                    for i in range(item.childCount()):
                        show |= walk(item.child(i))
                    if text and show:
                        item.setExpanded(True)
                item.setHidden(not show)
                return show
            for i in range(tree.topLevelItemCount()):
                walk(tree.topLevelItem(i))
        filt.textChanged.connect(apply_filter)

        def set_flat(on, sort_col=None):
            state['flat'] = bool(on)
            flat_btn.blockSignals(True)
            flat_btn.setChecked(state['flat'])
            flat_btn.blockSignals(False)
            populate()
            if state['flat'] and sort_col is not None:
                tree.sortByColumn(sort_col, Qt.AscendingOrder)
        flat_btn.toggled.connect(lambda on: set_flat(on))
        # Clicking a column header in the grouped view = "sort by this": go flat.
        hdr.sectionClicked.connect(lambda col: None if state['flat'] else set_flat(True, col))
        expand_btn.clicked.connect(tree.expandAll)
        collapse_btn.clicked.connect(tree.collapseAll)

        def items_for(survey_id):
            found = []

            def walk(item):
                s = surveys_by_item.get(id(item))
                if s is not None and s.id == survey_id:
                    found.append((item, s))
                for i in range(item.childCount()):
                    walk(item.child(i))
            for i in range(tree.topLevelItemCount()):
                walk(tree.topLevelItem(i))
            return found

        def mark(survey_id, st):
            fetch_state[survey_id] = st
            try:
                for item, s in items_for(survey_id):
                    decorate(item, s)
            except RuntimeError:
                pass        # the browser was closed

        def selected_surveys():
            return [surveys_by_item[id(it)] for it in tree.selectedItems() if id(it) in surveys_by_item]

        def show_details():
            sel = selected_surveys()
            add_btn.setEnabled(bool(sel))
            add_btn.setText(f'Add {len(sel)} selected as layers' if len(sel) > 1
                            else 'Add selected as layer')
            if not sel:
                details.setHtml('')
                return
            s = sel[0]
            cov = (f'{100 * s.sky_fraction:.3g}% of the sky' if np.isfinite(s.sky_fraction) else '?')
            desc = (s.description[:700] + '…') if len(s.description) > 700 else s.description
            details.setHtml(
                f'<b>{s.title}</b><br><tt>{s.id}</tt><br><br>'
                f'<b>Regime:</b> {s.regime} / {s.group}<br>'
                f'<b>Band:</b> {s.band or "?"}<br>'
                f'<b>Native pixel:</b> {s.pixscale_arcsec:.3g}″<br>'
                f'<b>Data:</b> {"colour image (PNG/JPEG)" if s.is_colour else "FITS values"}<br>'
                f'<b>Frame:</b> {s.frame or "?"}<br><b>Coverage:</b> {cov}<br>'
                + (f'<b>Credit:</b> {s.copyright}<br>' if s.copyright else '')
                + f'<br>{desc}')
        tree.itemSelectionChanged.connect(show_details)

        # ── adding, with progress ─────────────────────────────────────────
        batch = {'n': 0, 'ok': 0, 'bad': 0}

        def finish_one(s, ok, msg=''):
            batch['ok' if ok else 'bad'] += 1
            mark(s.id, 'added' if ok else 'failed')
            done_n = batch['ok'] + batch['bad']
            try:
                prog.setValue(done_n)
                if done_n < batch['n']:
                    prog_lbl.setText(f'{"✓ Added" if ok else "✗ Failed"}: {s.title}'
                                     + (f' — {msg}' if msg else '')
                                     + f'   ({batch["n"] - done_n} still fetching)')
                else:
                    prog_lbl.setText(f'✓ Finished — added {batch["ok"]} of {batch["n"]}'
                                     + (f', {batch["bad"]} failed' if batch['bad'] else '')
                                     + '. New layers are on top in the Sky Layers window.')
                    prog.setFormat('done')
            except RuntimeError:
                pass

        def add(sel=None):
            sel = [s for s in (sel or selected_surveys())]
            if not sel:
                return
            res = 'native' if res_combo.currentIndex() == 0 else 'cube'
            if batch['ok'] + batch['bad'] >= batch['n']:     # previous batch finished: new one
                batch.update(n=0, ok=0, bad=0)
            batch['n'] += len(sel)
            prog.setRange(0, batch['n'])
            prog.setValue(batch['ok'] + batch['bad'])
            prog.setFormat('%v / %m')
            prog.show()
            prog_lbl.setText(f'Fetching {len(sel)} survey{"s" if len(sel) > 1 else ""} at {res} '
                             f'resolution… (native HST-class layers take ~15 s)')
            for s in sel:
                mark(s.id, 'fetching')
                self._add_hips_layer(s.id, s.title, fmt=s.fmt, pixscale_arcsec=s.pixscale_arcsec,
                                     resolution=res,
                                     on_done=lambda _l, s=s: finish_one(s, True),
                                     on_fail=lambda m, s=s: finish_one(s, False, m))
        add_btn.clicked.connect(lambda: add())
        tree.itemDoubleClicked.connect(
            lambda it, _c: add([surveys_by_item[id(it)]]) if id(it) in surveys_by_item else None)

        def got(surveys):
            state['surveys'] = surveys
            n_img = sum(1 for s in surveys if s.regime not in ('Density maps', 'Outreach'))
            status.setText(f'{n_img} image surveys (+{len(surveys) - n_img} density / outreach maps) '
                           f'cover this field. Double-click to add; Ctrl/Shift-click for several; '
                           f'click a column header to sort.')
            populate()

        try:
            ra, dec, r = self._sky_cube_cone()
        except Exception as e:
            status.setText(f'Cannot read the cube WCS: {e}')
            ra = None
        if ra is not None:
            self._sky_run(lambda: hcsky.discover_surveys(ra, dec, r), got,
                          lambda m: status.setText(f'Survey search failed: {m}'))
        self._survey_dlg = dlg
        if not self._sky_embed_browser('survey_browser', dlg, 'Surveys covering this field'):
            dlg.show()
            dlg.raise_()

    # ── the floating Sky Layers window ──────────────────────────────────────
    def _show_bkg_image_dialog(self):
        """Open the modeless Sky Layers window (Cube → Background Image…, 🌌 Bkg)."""
        if self.tool_host.bring_front('sky'):
            self._sky_refresh_rows()
            return
        dialog = QDialog(self)
        dialog.setWindowFlags(Qt.Tool | Qt.WindowStaysOnTopHint |
                              Qt.CustomizeWindowHint | Qt.WindowTitleHint |
                              Qt.WindowCloseButtonHint)
        dialog.setModal(False)
        dialog.setAttribute(Qt.WA_ShowWithoutActivating, True)
        dialog.setWindowTitle('Sky Layers')
        dialog.setMinimumWidth(ui_px(440))
        # The panel is a stack of pages: this base page, plus the survey /
        # archive / catalog browsers, which open IN the panel with a Back
        # button (see _sky_embed_browser) rather than as separate windows.
        outer = QVBoxLayout(dialog)
        outer.setContentsMargins(0, 0, 0, 0)
        sky_stack = QtWidgets.QStackedWidget()
        outer.addWidget(sky_stack)
        base_page = QWidget()
        sky_stack.addWidget(base_page)
        self._sky_stack = sky_stack
        self._sky_pages = {}
        layout = QVBoxLayout(base_page)
        layout.setSpacing(6)
        if not hasattr(self, '_sky_selected'):
            self._sky_selected = 'cube'

        # ── add layers ─────────────────────────────────────────────────────
        head = QHBoxLayout()
        head.addWidget(QLabel('Add a layer:'))
        head.addStretch()
        head.addWidget(QLabel('Resolution:'))
        res_combo = QComboBox()
        res_combo.addItems(['Native (sharp)', 'Cube grid'])
        res_combo.setToolTip('Native: the survey\'s own pixels, up to 8× finer than the cube '
                             '(≤3000 px a side).\nCube grid: resampled onto the cube\'s pixels '
                             '(small and fast, but blurs HST/JWST).')
        res_combo.setStyleSheet(self._SKY_COMBO_QSS)
        res_combo.setCurrentIndex(0 if getattr(self, '_sky_resolution', 'native') == 'native' else 1)
        res_combo.currentIndexChanged.connect(
            lambda i: setattr(self, '_sky_resolution', 'native' if i == 0 else 'cube'))
        head.addWidget(res_combo)
        layout.addLayout(head)
        survey_btn = QPushButton('🔭  Browse all surveys covering this field…')
        survey_btn.setFixedHeight(ui_px(28))
        survey_btn.setStyleSheet(self._SKY_BTN_QSS)
        survey_btn.setToolTip('Every HiPS image survey whose coverage includes the cube '
                              '(CDS MocServer — the list Aladin shows), from γ-rays to radio')
        survey_btn.clicked.connect(self._show_survey_browser)
        layout.addWidget(survey_btn)
        more = QHBoxLayout()
        for _t, _tip, _fn in (
                ('🛰  Archival images of this target', 'Pointed observations from MAST (HST, JWST…), ESO, '
                 'IRSA, Chandra and HEASARC.\nSky-survey images (Pan-STARRS, 2MASS, WISE, Planck …) '
                 'are left out: they are under "Browse all surveys covering this field".',
                 self._show_archive_browser),
                ('📂  Local FITS…', 'A FITS image on your disk, lined up with the cube by its sky coordinates',
                 self._add_local_fits)):
            b = QPushButton(_t)
            b.setFixedHeight(ui_px(28))
            b.setStyleSheet(self._SKY_BTN_QSS)
            b.setToolTip(_tip)
            b.clicked.connect(lambda _c=False, f=_fn: f())
            more.addWidget(b, 2 if 'Archiv' in _t else 1)
        layout.addLayout(more)
        cat_btn = QPushButton('✴  Catalog sources in this field…')
        cat_btn.setFixedHeight(ui_px(28))
        cat_btn.setStyleSheet(self._SKY_BTN_QSS)
        cat_btn.setToolTip('SIMBAD, NED, Gaia, Pan-STARRS, 2MASS, WISE, Chandra… and every VizieR table '
                           'covering the cube, drawn as markers')
        cat_btn.clicked.connect(self._show_catalog_browser)
        layout.addWidget(cat_btn)
        presets = QtWidgets.QGridLayout()
        presets.setSpacing(4)
        for i, (_name, _hips, _fmt) in enumerate(hcsky.PRESETS):
            b = QPushButton(_name)
            b.setFixedHeight(ui_px(26))
            b.setToolTip(f'HiPS {_hips}')
            b.clicked.connect(lambda _c=False, h=_hips, n=_name, f=_fmt:
                              self._add_hips_layer(h, n, f))
            presets.addWidget(b, i // 3, i % 3)
        layout.addLayout(presets)
        status = QLabel('')
        status.setWordWrap(True)
        layout.addWidget(status)
        busy = QLabel('')
        busy.setStyleSheet('color:#fbbf24;')
        layout.addWidget(busy)
        self._sky_status_lbl = status
        self._sky_busy_lbl = busy

        # ── the stack (top of the list = drawn on top) ─────────────────────
        layout.addWidget(QLabel('Layers (top = drawn on top; drag ⠿ to reorder):'))
        rows_host = QWidget()
        self._sky_rows_layout = QVBoxLayout(rows_host)
        self._sky_rows_layout.setContentsMargins(0, 0, 0, 0)
        self._sky_rows_layout.setSpacing(2)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(rows_host)
        scroll.setMinimumHeight(ui_px(110))
        scroll.setMaximumHeight(ui_px(230))
        layout.addWidget(scroll)

        sep = QFrame(); sep.setFrameShape(QFrame.HLine); sep.setFrameShadow(QFrame.Sunken)
        layout.addWidget(sep)

        # ── display settings of the selected image layer ───────────────────
        self._sky_props_title = QLabel('Selected layer:')
        self._sky_props_title.setWordWrap(True)
        layout.addWidget(self._sky_props_title)
        props = QWidget()
        pform = QtWidgets.QFormLayout(props)
        pform.setContentsMargins(0, 0, 0, 0)

        def _combo(items):
            c = QComboBox()
            c.setSizeAdjustPolicy(QComboBox.AdjustToContents)
            c.addItems(items)
            c.setStyleSheet(self._SKY_COMBO_QSS)
            return c
        w_cmap = _combo(['gray', 'gray_r', 'viridis', 'plasma', 'inferno', 'magma', 'hot',
                         'cool', 'Blues', 'Reds', 'Greens', 'bwr', 'seismic'])
        w_scale = _combo(['Linear', 'Log', 'Square root', 'Asinh'])
        w_stretch = _combo(['minmax', '99.9%', '99.5%', '99%', '98%', '95%', 'zscale'])
        w_stretch.setToolTip('Clip level (zscale = DS9-style)')
        w_bright = QtWidgets.QSlider(Qt.Horizontal); w_bright.setRange(-100, 100)
        w_contrast = QtWidgets.QSlider(Qt.Horizontal); w_contrast.setRange(10, 300)
        pform.addRow('Colormap:', w_cmap)
        pform.addRow('Scale:', w_scale)
        pform.addRow('Stretch:', w_stretch)
        pform.addRow('Brightness:', w_bright)
        pform.addRow('Contrast:', w_contrast)
        layout.addWidget(props)
        cprops = QWidget()
        cform = QtWidgets.QFormLayout(cprops)
        cform.setContentsMargins(0, 0, 0, 0)
        c_colour = QPushButton()
        c_colour.setFixedHeight(ui_px(22))
        c_marker = _combo(list(self._SKY_MARKERS))
        c_size = QtWidgets.QSlider(Qt.Horizontal); c_size.setRange(3, 30)
        c_labels = QCheckBox('Show names')
        c_table = QPushButton('Table of sources…')
        c_table.setStyleSheet(self._SKY_BTN_QSS)
        cform.addRow('Colour:', c_colour)
        cform.addRow('Marker:', c_marker)
        cform.addRow('Size:', c_size)
        c_row = QHBoxLayout()
        c_row.addWidget(c_labels)
        c_row.addWidget(c_table, 1)
        cform.addRow('', c_row)
        cprops.hide()
        layout.addWidget(cprops)
        self._sky_prop_widgets = dict(cmap=w_cmap, scale=w_scale, stretch=w_stretch,
                                      bright=w_bright, contrast=w_contrast, box=props, cbox=cprops,
                                      colour=c_colour, marker=c_marker, size=c_size, labels=c_labels)

        def _apply_catalog_props():
            layer = self.sky.get(getattr(self, '_sky_selected', None))
            if layer is None or layer.kind != 'catalog':
                return
            layer.marker = self._SKY_MARKERS[c_marker.currentText()]
            layer.size = c_size.value()
            layer.labels = c_labels.isChecked()
            self._render_sky_layers()

        def _pick_colour():
            layer = self.sky.get(getattr(self, '_sky_selected', None))
            if layer is None or layer.kind != 'catalog':
                return
            col = QtWidgets.QColorDialog.getColor(QtGui.QColor(layer.color), dialog, 'Marker colour')
            if col.isValid():
                layer.color = col.name()
                self._render_sky_layers()
                self._sky_refresh_rows()
        c_colour.clicked.connect(_pick_colour)
        c_marker.currentTextChanged.connect(lambda _t: _apply_catalog_props())
        c_size.valueChanged.connect(lambda _v: _apply_catalog_props())
        c_labels.toggled.connect(lambda _v: _apply_catalog_props())
        c_table.clicked.connect(lambda: self._show_catalog_table(self.sky.get(self._sky_selected)))

        def _apply_props():
            layer = self.sky.get(getattr(self, '_sky_selected', None))
            if layer is None or layer.kind != 'image':
                return
            layer.cmap = w_cmap.currentText()
            layer.scale = w_scale.currentText()
            layer.stretch = w_stretch.currentText()
            self._render_sky_layers()

        def _apply_bc_sliders():
            layer = self.sky.get(getattr(self, '_sky_selected', None))
            if layer is None or layer.kind != 'image':
                return
            layer.brightness = w_bright.value() / 100.0
            layer.contrast = w_contrast.value() / 100.0
            self._sky_apply_bc(layer)          # colour limits only: instant
        for w in (w_cmap, w_scale, w_stretch):
            w.currentTextChanged.connect(lambda _t: _apply_props())
        for w in (w_bright, w_contrast):
            w.valueChanged.connect(lambda _v: _apply_bc_sliders())

        sep2 = QFrame(); sep2.setFrameShape(QFrame.HLine); sep2.setFrameShadow(QFrame.Sunken)
        layout.addWidget(sep2)

        # ── registration (shared by every sky layer) ───────────────────────
        layout.addWidget(QLabel('Registration — all layers (the cube\'s own coordinates are off):'))
        _nudge_spin_qss = (
            "QAbstractSpinBox { color:#eff0f1; background-color:#3c3f41; border:1px solid #555;"
            "  padding:1px 4px; min-width:38px; }"
            "QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { width:0px; border:none; }"
        )
        _nudge_btn_qss = (
            "QPushButton { color:#eff0f1; background-color:#55585a; border:1px solid #666;"
            "  border-radius:3px; font-weight:bold; }"
            "QPushButton:hover { background-color:#d7801a; color:#000; }"
            "QPushButton:pressed { background-color:#ffa02f; }"
        )

        def _make_nudge(val, tip, step=1):
            # Spinbox flanked by explicit −/+ buttons: the built-in arrows do not
            # render reliably under the dark stylesheet on macOS.
            if step == 1:
                sp = QtWidgets.QSpinBox()
                val = int(val)
            else:
                sp = QtWidgets.QDoubleSpinBox()
                sp.setDecimals(2)
            sp.setSingleStep(step)
            sp.setRange(-500, 500)
            sp.setValue(val)
            sp.setSuffix(' px')
            sp.setToolTip(tip)
            sp.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
            sp.setAlignment(Qt.AlignCenter)
            sp.setStyleSheet(_nudge_spin_qss)
            sp.setFixedHeight(ui_px(24))
            minus = QPushButton('−'); plus = QPushButton('+')
            for b in (minus, plus):
                b.setFixedSize(ui_px(24), ui_px(24))
                b.setStyleSheet(_nudge_btn_qss)
                b.setToolTip(tip)
            minus.clicked.connect(lambda: sp.setValue(sp.value() - step))
            plus.clicked.connect(lambda: sp.setValue(sp.value() + step))
            return sp, minus, plus

        offset_row = QHBoxLayout()
        offset_row.addWidget(QLabel('Align X:'))
        dx_spin, dx_minus, dx_plus = _make_nudge(self.sky.dx, 'Shift the sky layers left/right (cube pixels)')
        offset_row.addWidget(dx_minus); offset_row.addWidget(dx_spin); offset_row.addWidget(dx_plus)
        offset_row.addSpacing(10)
        offset_row.addWidget(QLabel('Y:'))
        dy_spin, dy_minus, dy_plus = _make_nudge(self.sky.dy, 'Shift the sky layers up/down (cube pixels)')
        offset_row.addWidget(dy_minus); offset_row.addWidget(dy_spin); offset_row.addWidget(dy_plus)
        offset_row.addStretch()
        layout.addLayout(offset_row)

        def _apply_nudge():
            self.sky.dx, self.sky.dy = dx_spin.value(), dy_spin.value()
            self._render_sky_layers()
        dx_spin.valueChanged.connect(lambda _v: _apply_nudge())
        dy_spin.valueChanged.connect(lambda _v: _apply_nudge())

        # One layer's own shift, for an image whose astrometry is off (e.g. HST).
        own_lbl = QLabel('Only the selected layer (that image\'s coordinates are off):')
        layout.addWidget(own_lbl)
        own_row = QHBoxLayout()
        _tip = ('Moves this layer alone, in cube pixels. It is never written to the cube: '
                '"Write to cube WCS" and "Export alignment" use the all-layers shift only.')
        ox, ox_minus, ox_plus = _make_nudge(0, _tip, 0.25)
        oy, oy_minus, oy_plus = _make_nudge(0, _tip, 0.25)
        own_row.addWidget(QLabel('Align X:'))
        for w in (ox_minus, ox, ox_plus):
            own_row.addWidget(w)
        own_row.addSpacing(10)
        own_row.addWidget(QLabel('Y:'))
        for w in (oy_minus, oy, oy_plus):
            own_row.addWidget(w)
        own_row.addStretch()
        layout.addLayout(own_row)
        self._sky_prop_widgets.update(own=(ox, oy), own_all=(own_lbl, ox, oy, ox_minus, ox_plus,
                                                             oy_minus, oy_plus))

        def _apply_own_nudge():
            layer = self.sky.get(getattr(self, '_sky_selected', None))
            if layer is not None and layer.kind != 'cube':
                layer.dx, layer.dy = ox.value(), oy.value()
                self._render_sky_layers()
        ox.valueChanged.connect(lambda _v: _apply_own_nudge())
        oy.valueChanged.connect(lambda _v: _apply_own_nudge())

        lock_row = QHBoxLayout()
        lock_btn = QPushButton('💾 Write to cube WCS')
        lock_btn.setToolTip('Apply the Align X/Y shift to the cube FITS WCS so the cube is '
                            'registered to the sky layers (saves a backup of the original WCS first)')
        restore_btn = QPushButton('↩ Revert cube WCS')
        restore_btn.setToolTip('Undo the WCS update — restore the cube WCS from the saved backup')
        export_btn = QPushButton('📤 Export alignment')
        export_btn.setToolTip('Write the Align X/Y shift, as a sky offset, to '
                              '<cube>.hst_alignment.json beside the cube. The cube and its WCS '
                              'are NOT changed and nothing needs refitting: plotting tools apply '
                              'the offset when maps are drawn.')
        for b in (lock_btn, restore_btn, export_btn):
            b.setFixedHeight(ui_px(26))
            b.setStyleSheet(self._SKY_BTN_QSS)
            b.setMinimumWidth(b.sizeHint().width())
            lock_row.addWidget(b)
        lock_row.addStretch()
        layout.addLayout(lock_row)
        lock_btn.clicked.connect(lambda: self._lock_in_wcs(dx_spin, dy_spin, status))
        restore_btn.clicked.connect(lambda: self._restore_original_wcs(dx_spin, dy_spin, status))
        export_btn.clicked.connect(lambda: self._export_alignment(dx_spin, dy_spin, status))

        bottom = QHBoxLayout()
        clr_btn = QPushButton('Remove all sky layers')
        clr_btn.setStyleSheet(self._SKY_BTN_QSS)
        clr_btn.clicked.connect(lambda: [self._clear_bkg_image(), status.setText('Sky layers cleared.')])
        close_btn = QPushButton('Close')
        close_btn.clicked.connect(dialog.close)
        bottom.addWidget(clr_btn)
        bottom.addStretch()
        bottom.addWidget(close_btn)
        layout.addLayout(bottom)

        self._sky_dlg = dialog
        self._sky_refresh_rows()
        dialog.setMinimumWidth(max(ui_px(440), layout.minimumSize().width()))
        self.tool_host.adopt('sky', dialog, 'Sky Layers')

    def _sky_refresh_rows(self):
        """Rebuild the layer rows (top of the stack first) and the property panel."""
        table = getattr(self, '_cat_table', None)
        if table is not None and self.tool_host.is_open('catalog'):
            self._fill_catalog_table(table['layer'])
        lay = getattr(self, '_sky_rows_layout', None)
        dlg = getattr(self, '_sky_dlg', None)
        if lay is None or dlg is None:
            return
        while lay.count():
            item = lay.takeAt(0)
            if item.widget() is not None:
                item.widget().hide()
                item.widget().deleteLater()
        if self.sky.get(getattr(self, '_sky_selected', None)) is None:
            self._sky_selected = 'cube'
        for layer in reversed(self.sky.layers):
            lay.addWidget(self._sky_row_widget(layer))
        lay.addStretch()
        self._sky_bind_props()

    def _sky_row_widget(self, layer):
        """One stack row: visible ☐, name (click to select), opacity, ▲ ▼, ✕."""
        row = QFrame()
        row.setObjectName('skyRow')     # style the row only: QLabel is a QFrame too
        selected = layer.id == getattr(self, '_sky_selected', None)
        row.setStyleSheet("QFrame#skyRow { background:#2d3138; border:1px solid #d7801a; border-radius:3px; }"
                          if selected else
                          "QFrame#skyRow { background:#24272d; border:1px solid #2f343c; border-radius:3px; }")
        h = QHBoxLayout(row)
        h.setContentsMargins(4, 2, 4, 2)
        h.setSpacing(4)
        h.addWidget(_DragGrip(self, layer.id))
        vis = QCheckBox()
        vis.setChecked(bool(layer.visible))
        vis.setToolTip('Show / hide this layer')
        vis.toggled.connect(lambda on, i=layer.id: self._sky_set_visible(i, on))
        h.addWidget(vis)
        name = QPushButton(('▣ ' if layer.kind == 'cube' else '✴ ' if layer.kind == 'catalog' else '')
                           + layer.name + (f'  ({len(layer)})' if layer.kind == 'catalog' else ''))
        name.setFlat(True)
        name.setStyleSheet("QPushButton { text-align:left; border:none; color:%s; }"
                           % (layer.color if layer.kind == 'catalog' else
                              '#ffb347' if selected else '#eff0f1'))
        name.setToolTip(self._sky_layer_tooltip(layer))
        name.clicked.connect(lambda _c=False, i=layer.id: self._sky_select(i))
        h.addWidget(name, 1)
        op = QtWidgets.QSlider(Qt.Horizontal)
        op.setRange(0, 100)
        op.setValue(int(round(layer.opacity * 100)))
        op.setFixedWidth(ui_px(90))
        op.setToolTip('Opacity')
        pct = QLabel(f'{op.value()}%')
        pct.setMinimumWidth(ui_px(32))

        def _op(v, i=layer.id, lbl=pct):
            lbl.setText(f'{v}%')
            self._sky_set_opacity(i, v)
        op.valueChanged.connect(_op)
        h.addWidget(op)
        h.addWidget(pct)
        for sym, step, tip in (('▲', +1, 'Move up (drawn above the next layer)'),
                               ('▼', -1, 'Move down')):
            b = QPushButton(sym)
            b.setFixedSize(ui_px(22), ui_px(22))
            b.setToolTip(tip)
            b.clicked.connect(lambda _c=False, i=layer.id, s=step: self._sky_move(i, s))
            h.addWidget(b)
        rm = QPushButton('✕')
        rm.setFixedSize(ui_px(22), ui_px(22))
        rm.setEnabled(layer.kind != 'cube')
        rm.setToolTip('Remove this layer' if layer.kind != 'cube' else 'The cube cannot be removed')
        rm.clicked.connect(lambda _c=False, i=layer.id: self._sky_remove(i))
        h.addWidget(rm)
        return row

    @staticmethod
    def _sky_layer_tooltip(layer):
        if layer.kind == 'cube':
            return 'The data cube (its opacity is the α slider in the toolbar too)'
        src = layer.source or {}
        bits = [f"{src.get('kind', '?')}: {src.get('id', '')}"]
        if layer.kind == 'image':
            ny, nx = layer.data.shape[:2]
            bits.append(f'{nx}×{ny} px{" RGB" if layer.is_rgb else ""}')
        elif layer.kind == 'catalog':
            bits.append(f'{len(layer)} sources, from {src.get("via", "?")}. Catalogs are always drawn above images.')
        return '\n'.join(bits)

    def _sky_select(self, layer_id):
        self._sky_selected = layer_id
        self._sky_refresh_rows()

    def _sky_move(self, layer_id, step):
        self.sky.move(layer_id, step)
        self._render_sky_layers()
        self._sky_refresh_rows()

    def _sky_remove(self, layer_id):
        self.sky.remove(layer_id)
        self.__dict__.get('_sky_display_cache', {}).pop(layer_id, None); self.__dict__.get('_sky_pixels_cache', {}).pop(layer_id, None)
        if not self.sky.sky_layers():
            self._clear_bkg_image()      # also restores full cube opacity
            return
        self._render_sky_layers()
        self._sky_refresh_rows()

    def _sky_bind_props(self):
        """Point the display-settings panel at the selected layer (images only)."""
        w = getattr(self, '_sky_prop_widgets', None)
        if not w:
            return
        layer = self.sky.get(getattr(self, '_sky_selected', None))
        is_img = layer is not None and layer.kind == 'image'
        is_cat = layer is not None and layer.kind == 'catalog'
        w['box'].setEnabled(is_img)
        w['box'].setVisible(not is_cat)
        w['cbox'].setVisible(is_cat)
        for sp, v in zip(w['own'], (getattr(layer, 'dx', 0.0), getattr(layer, 'dy', 0.0))):
            sp.blockSignals(True)
            sp.setValue(v)
            sp.blockSignals(False)
        for b in w['own_all']:
            b.setEnabled(is_img or is_cat)
        if is_cat:
            self._sky_props_title.setText(f'Selected catalog: {layer.name}   (hover a marker for a summary, '
                                          'click it for the full entry)')
            for key in ('marker', 'size', 'labels'):
                w[key].blockSignals(True)
            w['marker'].setCurrentText(next((k for k, m in self._SKY_MARKERS.items() if m == layer.marker), 'Circle'))
            w['size'].setValue(int(layer.size))
            w['labels'].setChecked(bool(layer.labels))
            w['colour'].setStyleSheet(f'background:{layer.color}; border:1px solid #666; border-radius:3px;')
            for key in ('marker', 'size', 'labels'):
                w[key].blockSignals(False)
            return
        self._sky_props_title.setText(
            f'Selected layer: {layer.name}   (left-drag in the cube view: ↔ brightness, ↕ contrast)'
            if is_img else
            'Selected: the cube (left-drag in the cube view adjusts it; select an image '
            'layer to adjust that instead)')
        if not is_img:
            return
        for key in ('cmap', 'scale', 'stretch', 'bright', 'contrast'):
            w[key].blockSignals(True)
        w['cmap'].setCurrentText(layer.cmap)
        w['cmap'].setEnabled(not layer.is_rgb)
        w['cmap'].setToolTip('Colour images keep their own colours' if layer.is_rgb else '')
        w['scale'].setCurrentText(layer.scale)
        w['stretch'].setCurrentText(layer.stretch)
        w['bright'].setValue(int(round(layer.brightness * 100)))
        w['contrast'].setValue(int(round(layer.contrast * 100)))
        for key in ('cmap', 'scale', 'stretch', 'bright', 'contrast'):
            w[key].blockSignals(False)

    # ── WCS re-registration ───────────────────────────────────────────────────

    def _wcs_backup_path(self):
        """Path of the sidecar FITS that stores the cube's original WCS."""
        path = getattr(self, 'fits_path', None)
        if not path:
            return None
        base, _ext = os.path.splitext(path)
        return base + '_oldWCS.fits'

    def _lock_in_wcs(self, dx_spin, dy_spin, status_label):
        """Bake the current Align X/Y shift into the cube's FITS WCS.

        The Align nudge moves the background overlay by (dx, dy) cube pixels to
        sit on top of the cube data. Locking that in re-registers the cube to
        the background by shifting the spatial reference pixel: a feature now at
        cube pixel (p + dx, p + dy) takes on the sky coordinate the old WCS
        assigned to pixel p, i.e. CRPIX += (dx, dy).

        The original WCS is saved to a sidecar `*_oldWCS.fits` (once) before the
        first edit so it can always be restored. The on-disk cube header is
        updated in place; the already-fetched overlay stays put because the
        shift is folded into its extent and the nudge is reset to 0.
        """
        from astropy.io import fits as _fits
        path = getattr(self, 'fits_path', None)
        if not path or not os.path.exists(path):
            if status_label: status_label.setText('No cube file on disk to update.')
            return
        dx = int(dx_spin.value()); dy = int(dy_spin.value())
        if dx == 0 and dy == 0:
            if status_label: status_label.setText('Align X/Y are 0 — nothing to lock in.')
            return

        ext = getattr(self, 'fits_ext', 0)
        try:
            with _fits.open(path, mode='update') as hdul:
                # Locate the HDU holding the spatial WCS (prefer the tracked
                # extension; fall back to the first HDU that has CRPIX1).
                if not (ext < len(hdul) and 'CRPIX1' in hdul[ext].header):
                    ext = next((i for i in range(len(hdul))
                                if 'CRPIX1' in hdul[i].header), ext)
                hdr = hdul[ext].header
                if 'CRPIX1' not in hdr or 'CRPIX2' not in hdr:
                    if status_label: status_label.setText('Cube header has no CRPIX1/2 to adjust.')
                    return

                # Save the original WCS once, before the first modification.
                # NAXIS1/NAXIS2 are intentionally excluded: a header-only
                # PrimaryHDU has NAXIS==0 and would fail verification if they
                # were present (and they never change, so restore doesn't need
                # them).
                bkpath = self._wcs_backup_path()
                if bkpath and not os.path.exists(bkpath):
                    wcs_keys = ['WCSAXES','CRPIX1','CRPIX2',
                                'CRVAL1','CRVAL2','CDELT1','CDELT2','CTYPE1','CTYPE2',
                                'CUNIT1','CUNIT2','CD1_1','CD1_2','CD2_1','CD2_2',
                                'PC1_1','PC1_2','PC2_1','PC2_2','CROTA2','RADESYS','EQUINOX']
                    bk = _fits.Header()
                    bk['ORIGFILE'] = (os.path.basename(path), 'Cube this WCS came from')
                    bk['WCSEXT'] = (ext, 'HDU extension of the WCS')
                    for k in wcs_keys:
                        if k in hdr:
                            bk[k] = hdr[k]
                    _fits.PrimaryHDU(header=bk).writeto(
                        bkpath, overwrite=False, output_verify='silentfix')

                # Apply the shift to the reference pixel.
                hdr['CRPIX1'] = float(hdr['CRPIX1']) + dx
                hdr['CRPIX2'] = float(hdr['CRPIX2']) + dy
                hdr['HISTORY'] = (f'WCS re-registered to background: '
                                  f'CRPIX += ({dx}, {dy}) px [HyperCube]')
                hdul.flush()
        except Exception as e:
            if status_label: status_label.setText(f'Lock-in failed: {e}')
            return

        # Update the in-memory header/globals so the running session matches.
        # FITS_HEADER and self.fits_header are often the same object, so dedupe
        # by identity to avoid applying the shift twice.
        global FITS_HEADER
        seen = []
        for h in (getattr(self, 'fits_header', None), FITS_HEADER):
            if h is not None and 'CRPIX1' in h and all(h is not s for s in seen):
                h['CRPIX1'] = float(h['CRPIX1']) + dx
                h['CRPIX2'] = float(h['CRPIX2']) + dy
                seen.append(h)

        # Fold the nudge into every sky layer's extent so the view is unchanged,
        # then zero it (future fetches use the new WCS and need no offset).
        self.sky.shift_extents(dx, dy)
        self.sky.dx = 0
        self.sky.dy = 0
        for sp in (dx_spin, dy_spin):
            sp.blockSignals(True); sp.setValue(0); sp.blockSignals(False)
        if self.sky.sky_layers():
            self._render_sky_layers()

        bkname = os.path.basename(self._wcs_backup_path() or '')
        if status_label:
            status_label.setText(f'✓ WCS locked in (CRPIX += {dx}, {dy}). '
                                 f'Original saved to {bkname}.')

    def _export_alignment(self, dx_spin, dy_spin, status_label):
        """Write the Align X/Y shift as a sky offset, WITHOUT touching the cube.

        The alternative to `_lock_in_wcs` when the goal is registered maps
        rather than a re-registered cube: a fit is made on native pixels and
        does not depend on the WCS, so a plotting tool can apply the offset at
        draw time and nothing needs refitting.

        The sky shift is the one `_lock_in_wcs` would impose. Locking in sets
        CRPIX += (dx, dy), after which pixel p carries the old sky coordinate of
        p - d; so the offset to ADD to a position computed from the current WCS
        is sky(c - d) - sky(c), evaluated at the cube centre c and reported as
        (dRA east-positive, dDec) in arcsec. The current CRPIX/CRVAL are
        recorded so a reader can refuse the offset once the WCS has changed.
        """
        import json as _json
        from datetime import datetime as _dt, timezone as _tz
        from astropy.io import fits as _fits
        from astropy.wcs import WCS as _WCS
        path = getattr(self, 'fits_path', None)
        if not path or not os.path.exists(path):
            if status_label: status_label.setText('No cube file on disk to export for.')
            return
        dx = int(dx_spin.value()); dy = int(dy_spin.value())
        ext = getattr(self, 'fits_ext', 0)
        try:
            with _fits.open(path, memmap=True) as hdul:
                if not (ext < len(hdul) and 'CRPIX1' in hdul[ext].header):
                    ext = next((i for i in range(len(hdul))
                                if 'CRPIX1' in hdul[i].header), ext)
                hdr = hdul[ext].header.copy()
            wcs = _WCS(hdr).celestial
            nx = int(hdr.get('NAXIS1', FITS_DATA.shape[-1] if FITS_DATA is not None else 1))
            ny = int(hdr.get('NAXIS2', FITS_DATA.shape[-2] if FITS_DATA is not None else 1))
            cx, cy = (nx - 1) / 2.0, (ny - 1) / 2.0
            here = wcs.pixel_to_world(cx, cy)
            there = wcs.pixel_to_world(cx - dx, cy - dy)
            dra, ddec = here.spherical_offsets_to(there)
            record = {
                'cube': os.path.basename(path),
                'cube_path': path,
                'extension': ext,
                'background': ', '.join(l.name for l in self.sky.sky_layers()
                                        if l.kind == 'image'),
                'dx_pix': dx,
                'dy_pix': dy,
                'sky_shift_dra_arcsec': round(float(dra.to_value('arcsec')), 4),
                'sky_shift_ddec_arcsec': round(float(ddec.to_value('arcsec')), 4),
                'convention': ('ADD (dRA east-positive, dDec) to sky positions computed '
                               'from the recorded WCS to register onto the background'),
                'wcs': {k: float(hdr[k]) for k in ('CRPIX1', 'CRPIX2', 'CRVAL1', 'CRVAL2')
                        if k in hdr},
                'exported_utc': _dt.now(_tz.utc).isoformat(timespec='seconds'),
            }
            out = os.path.splitext(path)[0] + '.hst_alignment.json'
            with open(out, 'w') as fh:
                _json.dump(record, fh, indent=2)
        except Exception as e:
            if status_label: status_label.setText(f'Export failed: {e}')
            return
        if status_label:
            status_label.setText(
                f'✓ Exported ({dx}, {dy}) px = ΔRA {record["sky_shift_dra_arcsec"]:+.2f}″, '
                f'ΔDec {record["sky_shift_ddec_arcsec"]:+.2f}″ to {os.path.basename(out)} '
                f'(cube unchanged)')

    def _restore_original_wcs(self, dx_spin, dy_spin, status_label):
        """Restore the cube WCS from the `*_oldWCS.fits` backup."""
        from astropy.io import fits as _fits
        path = getattr(self, 'fits_path', None)
        bkpath = self._wcs_backup_path()
        if not path or not bkpath or not os.path.exists(bkpath):
            if status_label: status_label.setText('No saved WCS backup found to restore.')
            return
        try:
            bk = _fits.getheader(bkpath)
            ext = int(bk.get('WCSEXT', getattr(self, 'fits_ext', 0)))
            restore_keys = [k for k in bk.keys()
                            if k not in ('SIMPLE','BITPIX','NAXIS','EXTEND',
                                         'ORIGFILE','WCSEXT','COMMENT','HISTORY')]
            with _fits.open(path, mode='update') as hdul:
                if not (ext < len(hdul) and 'CRPIX1' in hdul[ext].header):
                    ext = next((i for i in range(len(hdul))
                                if 'CRPIX1' in hdul[i].header), ext)
                hdr = hdul[ext].header
                for k in restore_keys:
                    hdr[k] = bk[k]
                hdr['HISTORY'] = 'WCS restored from backup [HyperCube]'
                hdul.flush()
                new_hdr = hdul[ext].header.copy()
        except Exception as e:
            if status_label: status_label.setText(f'Restore failed: {e}')
            return

        # Sync in-memory header/globals.
        global FITS_HEADER
        for h in (getattr(self, 'fits_header', None), FITS_HEADER):
            if h is not None:
                for k in restore_keys:
                    if k in new_hdr:
                        h[k] = new_hdr[k]

        self.sky.dx = 0
        self.sky.dy = 0
        for l in self.sky.layers:            # catalogs follow the WCS by themselves
            if l.kind == 'catalog':
                l.locate(FITS_HEADER, int(FITS_DATA.shape[-1]), int(FITS_DATA.shape[-2]))
        for sp in (dx_spin, dy_spin):
            sp.blockSignals(True); sp.setValue(0); sp.blockSignals(False)
        if self.sky.sky_layers():
            self._render_sky_layers()
        if status_label:
            status_label.setText('✓ Original WCS restored. Re-add the '
                                 'image layers to realign them to it.')

    def _update_divider_grip(self):
        """Widen and mark the cube/spectrum divider while one side is hidden.

        At its normal 5 px it sits flush against the window edge, where the
        window manager takes the drag as a window resize.
        """
        left, right = self.splitter.sizes()
        hidden = left == 0 or right == 0
        self._divider_grip.setText("▶" if left == 0 else "◀")
        self._divider_grip.setVisible(hidden)
        width = ui_px(18) if hidden else 5
        if self.splitter.handleWidth() != width:
            self.splitter.setHandleWidth(width)

    def _reset_panel_layout(self):
        """Bring back any panel hidden by dragging a divider to the edge."""
        w = max(600, self.splitter.width())
        self.splitter.setSizes([int(w * 0.37), int(w * 0.63)])
        dock = self.fit_params_dock
        if dock is not None and dock.isVisible():
            h = max(400, self.right_splitter.height())
            self.right_splitter.setSizes([int(h * 0.54), int(h * 0.46)])
        self._update_divider_grip()

    def _cube_reset_view(self):
        """Reset the cube viewport to its state at FITS load time:
        - B/W (gray) colormap
        - Linear scaling, 99% stretch
        - Fit-window zoom (full image visible)
        """
        if not hasattr(self, '_last_data') or self._last_data is None:
            return

        # Reset toolbar combos (blockSignals to avoid double-redraw)
        self.scale_combo.blockSignals(True)
        self.stretch_combo.blockSignals(True)
        self.scale_combo.setCurrentText("Linear")
        self.stretch_combo.setCurrentText("99%")
        self.scale_combo.blockSignals(False)
        self.stretch_combo.blockSignals(False)

        # Redraw with gray cmap, original data
        if FITS_DATA is not None:
            self.draw_image(FITS_DATA, cmap='gray', scale='linear', from_fits=True)
        elif self._last_data is not None:
            self.draw_image(self._last_data, cmap='gray', scale='linear',
                            from_fits=getattr(self, '_last_from_fits', False))

        # Reset zoom to fit window
        self._cube_zoom_apply(mode='fit_window')
        self._sync_zoom_combo()

    def _cube_redraw_with_current_settings(self):
        """Redraw the cube image using current toolbar stretch and scale settings."""
        if not hasattr(self, '_last_data') or self._last_data is None:
            return
        self.draw_image(
            self._last_data,
            cmap=self._last_cmap,
            scale=self._last_scale,
            from_fits=self._last_from_fits
        )

    def _init_placeholder_canvas(self):
        """Draw the HyperCube logo centred on a dark canvas before a FITS file is loaded."""
        fig = self.canvas.figure
        fig.patch.set_facecolor('#14171f')
        ax = fig.add_subplot(111)
        ax.set_facecolor('#14171f')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        for spine in ax.spines.values():
            spine.set_visible(False)

        try:
            logo_path = resource_path('hypercube_logo.png')
            logo = plt.imread(logo_path)
            # Place logo in a centred inset axes so it scales with the window
            logo_ax = fig.add_axes([0.2, 0.2, 0.6, 0.6])
            logo_ax.imshow(logo)
            logo_ax.axis('off')
        except Exception:
            # Fallback to text if image can't be loaded
            ax.text(0.5, 0.55, 'HYPERCUBE',
                    transform=ax.transAxes, ha='center', va='center',
                    fontsize=ui_fs(28), fontweight='bold', color='#d7801a',
                    fontfamily='monospace')

        _open_sc = '⌘O' if sys.platform == 'darwin' else 'Ctrl+O'
        ax.text(0.5, 0.1, f'Drop a FITS file here or press {_open_sc}  (File → Open FITS Cube…)',
                transform=ax.transAxes, ha='center', va='center',
                fontsize=ui_fs(11), color='#888888')

        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
        self.canvas.draw()

    def set_fit_params_window(self, fit_params_window):
        """Store the reference to FitParamsWindow after it's created."""
        self.fit_params_window = fit_params_window


    def on_mouse_move(self, event):
        global spectrum
        """Update rectangle position and spectrum in right panel."""
        if self.locked:
            return  # Do nothing if locked
        if getattr(self, '_bc_drag_active', False):
            return  # Suppress spaxel update during brightness/contrast drag
        
        if not event.inaxes:
            # Leaving the image re-arms the hover, so coming back to the same
            # spaxel redraws it (e.g. after a refit while the cursor was away).
            self._last_hover_xy = None
        if (event.inaxes) and (self.is_1d_spectrum == False):
            # Round to nearest integer spaxel centre in display coords.
            _xd = int(np.floor(event.xdata + 0.5))
            _yd = int(np.floor(event.ydata + 0.5))
            # Map display coords back to original data coords (undo rotate/flip)
            x, y = self._cube_transform_coords(_xd, _yd)
            # Motion events arrive many times per spaxel; everything below
            # depends only on (x, y), so redrawing for the same spaxel is waste.
            if ((x, y) == getattr(self, '_last_hover_xy', None)
                    and self.current_spaxel == (x, y)):
                return
            self._last_hover_xy = (x, y)
            self.cursor_pos = (x, y)

            if self.fits_data is not None:
                self.current_spaxel = (x, y)
                spectrum = self.get_spectrum_at_spaxel(x, y)
                self.update_spectrum_panel(spectrum)
                
                # Update red rectangle position (drawn by the blit in
                # update_spaxel_overlay, not by a full canvas redraw)
                self.red_rect.set_xy((_xd - 0.5, _yd - 0.5))
                self.red_rect.set_visible(True)

                # Always update the spaxel info overlay on the image
                self.update_spaxel_overlay(x, y)
                
                # Update fit result buttons in the side panel (only when it exists).
                # _hover_active lets rebuild_plot defer a pPXF re-fit until the
                # cursor rests; clicks, edits and fits still compute at once.
                if self.fit_params_window is not None:
                    self._hover_active = True
                    try:
                        self.update_buttons(x, y)
                    finally:
                        self._hover_active = False




    def _spectrum_hbar_pan(self, value):
        """Pan the spectrum axes horizontally from the scrollbar position (0-1000)."""
        if not hasattr(self, 'spectrum_ax') or self.spectrum_ax is None:
            return
        if not hasattr(self, '_spec_wav_min') or self._spec_wav_min is None:
            return
        xlim = self.spectrum_ax.get_xlim()
        view_w = xlim[1] - xlim[0]
        full_w = self._spec_wav_max - self._spec_wav_min
        pan_range = full_w - view_w
        if pan_range <= 0:
            return
        frac = value / 1000.0
        new_x0 = self._spec_wav_min + frac * pan_range
        self.spectrum_ax.set_xlim(new_x0, new_x0 + view_w)
        self.spectrum_canvas.draw_idle()

    def _spectrum_update_hbar(self):
        """Sync the spectrum scrollbar to the current xlim.
        Shows/hides it based on whether the view is zoomed in."""
        if not hasattr(self, 'spec_hbar') or not hasattr(self, 'spectrum_ax'):
            return
        if self.spectrum_ax is None or not hasattr(self, '_spec_wav_min'):
            return
        xlim = self.spectrum_ax.get_xlim()
        view_w = xlim[1] - xlim[0]
        full_w = self._spec_wav_max - self._spec_wav_min
        pan_range = full_w - view_w
        if pan_range <= 1e-6:
            self.spec_hbar.hide()
            return
        self.spec_hbar.show()
        frac = (xlim[0] - self._spec_wav_min) / pan_range
        self.spec_hbar.blockSignals(True)
        self.spec_hbar.setValue(int(np.clip(frac, 0, 1) * 1000))
        self.spec_hbar.blockSignals(False)

    def on_spectrum_mouse_move(self, event):
        """Handle mouse movement in the spectrum plot."""
        if event.inaxes == self.spectrum_ax:
            # Update the cursor position in the spectrum plot
            self.spectrum_cursor_pos = (event.xdata, event.ydata)

            # Show a horizontal-resize cursor when hovering over a locked span
            if (self._chanmap_locked and self._chanmap_span is not None
                    and event.xdata is not None and not self._chanmap_active):
                wav0, wav1 = self._span_x_extent(self._chanmap_span)
                if wav0 <= event.xdata <= wav1:
                    self.spectrum_canvas.setCursor(Qt.PointingHandCursor)
                else:
                    self.spectrum_canvas.setCursor(Qt.ArrowCursor)
            elif not self._chanmap_drag_active:
                self.spectrum_canvas.setCursor(Qt.ArrowCursor)

            # Update channel map span while C is held
            if self._chanmap_active and self._chanmap_span is not None and event.xdata is not None:
                pass  # handled below
            # Update any active subtraction window spans
            if event.xdata is not None:
                for _key, _sm in self._submap.items():
                    if _sm['active'] and _sm['span'] is not None:
                        _x0 = min(_sm['start'], event.xdata)
                        _x1 = max(_sm['start'], event.xdata)
                        self._span_set_x_extent(_sm['span'], _x0, _x1)
            # Update channel map span while C is held (main)
            if self._chanmap_active and self._chanmap_span is not None and event.xdata is not None:
                wav = event.xdata
                x0 = min(self._chanmap_start, wav)
                x1 = max(self._chanmap_start, wav)
                self._span_set_x_extent(self._chanmap_span, x0, x1)
                self.spectrum_canvas.draw_idle()

            # Update wavelength/flux overlay
            if hasattr(self, 'spectrum_info_text') and event.xdata is not None:
                _pix = int(np.argmin(np.abs(wavelengths - event.xdata))) if wavelengths is not None else "—"
                self.spectrum_info_text.set_text(
                    f"px  {_pix}\n\u03bb  {event.xdata:.4f}\nF  {event.ydata:.4e}"
                )
                self.spectrum_canvas.draw_idle()
    
            # If we are in the middle of drawing a line, update the line's end position
            if self.drawing_line and self.current_line:
                # Get current position and update the line end coordinates
                end_x, end_y = self.spectrum_cursor_pos
                self.current_line.set_xdata([self.line_start[0], end_x])
                self.current_line.set_ydata([self.line_start[1], end_y])

                # Redraw the canvas to reflect the updated line
                self.spectrum_canvas.draw()

            # If we are drawing a spline, update the live rubber-band segment
            if self._spline_drawing and self._spline_knots:
                self._spline_redraw_preview()

            # If we are selecting a polynomial range, update the live preview
            if self._poly_drawing and self._poly_x1 is not None:
                self._poly_redraw_preview()


    def on_mouse_press(self, event):
        """Start zoom selection, or begin dragging a locked channel map span."""
        if event.button == 1 and event.inaxes == self.spectrum_ax and event.xdata is not None:
            # If click lands inside a locked channel map span, enter drag mode
            if (self._chanmap_locked and self._chanmap_span is not None
                    and not self._chanmap_active):
                wav0, wav1 = self._span_x_extent(self._chanmap_span)
                if wav0 <= event.xdata <= wav1:
                    self._chanmap_drag_active      = True
                    self._chanmap_drag_x_start     = event.xdata
                    self._chanmap_drag_wav_start   = (wav0, wav1)
                    self._chanmap_drag_last_centre = (wav0 + wav1) / 2
                    return  # consume event — don't start zoom
            # Normal zoom start
            self.zoom_start_x = event.xdata
            if self.zoom_rect:
                self.zoom_rect.remove()
            self.zoom_rect = self.spectrum_ax.axvspan(self.zoom_start_x, self.zoom_start_x, color='grey', alpha=0.3)
            self.spectrum_canvas.draw_idle()

    def on_mouse_drag(self, event):
        """Update zoom selection rectangle, or slide a dragged channel map span."""
        if event.button == 1 and event.inaxes == self.spectrum_ax and event.xdata is not None:
            # Channel map span drag
            if self._chanmap_drag_active and self._chanmap_drag_wav_start is not None:
                wav0_s, wav1_s = self._chanmap_drag_wav_start
                delta   = event.xdata - self._chanmap_drag_x_start
                new_w0  = wav0_s + delta
                new_w1  = wav1_s + delta
                self._span_set_x_extent(self._chanmap_span, new_w0, new_w1)
                self._chanmap_draw_handles()
                self._chanmap_update_centre_display()
                self.spectrum_canvas.draw_idle()
                # Recompute channel map live, throttled to one update per wavelength channel
                new_centre = (new_w0 + new_w1) / 2
                last_centre = getattr(self, '_chanmap_drag_last_centre', None)
                chan_step = abs(wavelengths[1] - wavelengths[0]) if wavelengths is not None and len(wavelengths) > 1 else 0
                if last_centre is None or abs(new_centre - last_centre) >= chan_step:
                    self._chanmap_drag_last_centre = new_centre
                    self._compute_channel_map(new_w0, new_w1)
                return  # don't update zoom rect
            # Normal zoom drag
            if self.zoom_start_x is not None:
                x_end = event.xdata
                if self.zoom_rect:
                    self.zoom_rect.remove()
                self.zoom_rect = self.spectrum_ax.axvspan(self.zoom_start_x, x_end, color='grey', alpha=0.3)
                self.spectrum_canvas.draw_idle()

    def on_mouse_release(self, event):
        """Apply zoom when mouse is released, or finalise a channel map span drag."""
        if event.button == 1 and event.inaxes == self.spectrum_ax:
            # Finalise channel map drag
            if self._chanmap_drag_active:
                self._chanmap_drag_active   = False
                self._chanmap_drag_x_start  = None
                self._chanmap_drag_wav_start = None
                if self._chanmap_span is not None:
                    wav0, wav1 = self._span_x_extent(self._chanmap_span)
                    self._compute_channel_map(wav0, wav1)
                return  # don't trigger zoom

            # Normal zoom release
            if self.zoom_start_x is not None:
                zoom_end_x = event.xdata
                if zoom_end_x is not None and self.zoom_start_x != zoom_end_x:
                    x_min, x_max = min(self.zoom_start_x, zoom_end_x), max(self.zoom_start_x, zoom_end_x)
                    self.spectrum_ax.set_xlim(x_min, x_max)
                    self._spectrum_update_hbar()
                    self.zoom_limits = (x_min, x_max)
                    self.zoom_active = True

                    mask = (wavelengths >= x_min) & (wavelengths <= x_max)
                    if np.any(mask):
                        y_min, y_max = np.nanmin(self.spectrum_line.get_ydata()[mask]), np.nanmax(self.spectrum_line.get_ydata()[mask])
                    else:
                        y_min, y_max = np.nanmin(self.spectrum_line.get_ydata()), np.nanmax(self.spectrum_line.get_ydata())

                    padding = self.zoom_pad * (y_max - y_min)
                    self.spectrum_ax.set_ylim(y_min - padding/2, y_max + padding)
                    self.spectrum_ax.figure.canvas.draw_idle()

                if self.zoom_rect:
                    self.zoom_rect.remove()
                    self.zoom_rect = None
                self.zoom_start_x = None

    def show_context_menu(self, event):
        if event.button == 3:  # Right-click
            menu = QMenu(self)
            reset_action = menu.addAction("Reset Zoom")
            action = menu.exec_(self.spectrum_canvas.mapToGlobal(event.guiEvent.pos()))
            if action == reset_action:
                self.reset_zoom()

    def reset_zoom(self):
        """Reset zoom to the full spectrum range for both x and y axes."""
        self.spectrum_ax.set_xlim(wavelengths.min(), wavelengths.max())
    
        # Compute full y-range and apply padding
        y_min, y_max = np.nanmin(self.spectrum_line.get_ydata()), np.nanmax(self.spectrum_line.get_ydata())
        padding = self.zoom_pad * (y_max - y_min)
        self.spectrum_ax.set_ylim(y_min - padding/2, y_max + padding)
    
        self.zoom_active = False
        self.spectrum_canvas.draw_idle()  # Ensure the reset happens immediately

    

    def press_scaleflux_button(self):
        if FITS_DATA is None:
            QMessageBox.information(self, 'Flux Scale Factor', 'Open a FITS file first.')
            return
        cur = _safe_float(self.fluxscalefactor)
        val, ok = QInputDialog.getDouble(
            self, 'Flux Scale Factor',
            'Multiply cube flux (and measurement errors) by factor:',
            float(cur) if np.isfinite(cur) and cur != 0 else 1.0,
            1e-30, 1e30, 6)
        if ok and val != 0:
            tb = QLineEdit(str(val))
            self.scale_flux(tb)

    def press_scaleWL_button(self):
        if FITS_DATA is None:
            QMessageBox.information(self, 'Wavelength Scale Factor', 'Open a FITS file first.')
            return
        cur = _safe_float(self.WLscalefactor)
        val, ok = QInputDialog.getDouble(
            self, 'Wavelength Scale Factor',
            'Multiply wavelength axis by factor (e.g. 10 for nm → Å):',
            float(cur) if np.isfinite(cur) and cur != 0 else 1.0,
            1e-12, 1e12, 6)
        if ok and val != 0:
            tb = QLineEdit(str(val))
            self.scale_WL(tb)

    def scale_flux(self, text_box):
        global FITS_DATA, ERROR_CUBE
        self.fluxscalefactor = text_box.text()
        FITS_DATA = FITS_DATA * np.float64(self.fluxscalefactor)
        self.fits_data = FITS_DATA
        # S/N is invariant under a uniform flux scale (signal and noise scale
        # together), but the cached map belongs to the old array — drop it
        # rather than reason about which rescalings happen to be harmless.
        invalidate_snr_cache('flux rescaled')
        # The measurement errors are in the same units as the flux, so they
        # follow the same rescaling.
        if ERROR_CUBE is not None:
            ERROR_CUBE = ERROR_CUBE * np.float64(self.fluxscalefactor)
        text_box.hide()

    def scale_WL(self, text_box):
        global wavelengths
        self.WLscalefactor = text_box.text()
        wavelengths = wavelengths * np.float64(self.WLscalefactor)
        _new = wave_unit_after_scale(WAVE_UNIT, self.WLscalefactor)
        if _new is not None:
            if _new != WAVE_UNIT:
                print(f'Spectral unit: {wave_label()} x {self.WLscalefactor} -> {wave_label(_new)}')
            set_wave_unit(_new)
        elif float(self.WLscalefactor) != 1:
            print(f'Warning: {wave_label()} x {self.WLscalefactor} is not Å, nm or µm - '
                  f'labels still say {wave_label()}.')
        invalidate_snr_cache('wavelength axis rescaled')
        text_box.hide()

    def _set_data_loaded_actions_enabled(self, enabled=True):
        """Enable menu and toolbar actions that require a loaded FITS file."""
        self._data_loaded = bool(enabled)
        for act in getattr(self, '_xform_actions', []):
            act.setEnabled(bool(enabled) and not getattr(self, 'is_1d_spectrum', False))
        for attr in ('_act_wl_scale', '_act_flux_scale', '_act_meas_errors', '_act_selfsky'):
            act = getattr(self, attr, None)
            if act is not None:
                act.setEnabled(bool(enabled))

    def open_fits_file(self):
        """Opens a FITS file and stores header & data, handling 1D spectra, 3D cubes, and bintables"""
        print('Opening file...')
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Open File", "", "FITS Files (*.fits);;All Files (*)", options=options)
        if file_path:
            self._load_fits_from_path(file_path)

    # ── Load progress ─────────────────────────────────────────────────────────

    def _load_progress_begin(self, file_path, what='file'):
        """Hand the filename label's slot over to the progress bar.

        `what` names the thing being loaded ('file', 'template'), so the bar
        reads correctly for the other long operations that borrow it.
        """
        self._loading_file = True
        self._sb_file.hide()
        self._sb_load.setValue(0)
        self._sb_load.setFormat(f'Loading {what} %p%')
        self._sb_load.show()
        self._load_progress(0, f'Loading {os.path.basename(file_path)}…')

    def _load_progress(self, pct, note=None):
        """Move the bar to `pct` and repaint it.

        The loader runs on the GUI thread, so nothing redraws unless we pump the
        event loop by hand. User input is excluded from that pump deliberately:
        it keeps a second Open — or a second drop — from re-entering the loader
        while this one is part-way through rewriting the module globals.
        """
        bar = getattr(self, '_sb_load', None)
        if bar is None or not self._loading_file:
            return
        bar.setValue(int(min(100, max(0, pct))))
        if note:
            self.status_bar.showMessage(note)
        QApplication.processEvents(QEventLoop.ExcludeUserInputEvents)

    def _load_progress_end(self):
        """Put the filename label back, however the load ended."""
        self._loading_file = False
        bar = getattr(self, '_sb_load', None)
        if bar is not None:
            bar.hide()
            bar.setValue(0)
        self.status_bar.clearMessage()
        self._sb_file.setText(
            os.path.basename(getattr(self, 'fits_path', '') or '') or 'No file loaded')
        self._sb_file.show()

    # ── Drag and drop a FITS file onto the window ─────────────────────────────

    #: Suffixes we will open on a drop. `.fz` is Rice-tile-compressed FITS.
    _FITS_DROP_SUFFIXES = ('.fits', '.fit', '.fts',
                           '.fits.gz', '.fit.gz', '.fts.gz',
                           '.fits.fz', '.fits.bz2')

    @classmethod
    def _fits_path_from_mime(cls, mime):
        """The first local FITS file in a drag, or None if it carries none."""
        if mime is None or not mime.hasUrls():
            return None
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = url.toLocalFile()
            if path.lower().endswith(cls._FITS_DROP_SUFFIXES) and os.path.isfile(path):
                return path
        return None

    def dragEnterEvent(self, event):
        path = self._fits_path_from_mime(event.mimeData())
        if path is None or self._loading_file:
            event.ignore()
            return
        event.acceptProposedAction()
        self.status_bar.showMessage(f'Drop to load {os.path.basename(path)}')

    def dragMoveEvent(self, event):
        if self._loading_file or self._fits_path_from_mime(event.mimeData()) is None:
            event.ignore()
        else:
            event.acceptProposedAction()

    def dragLeaveEvent(self, event):
        self.status_bar.clearMessage()
        event.accept()

    def dropEvent(self, event):
        path = self._fits_path_from_mime(event.mimeData())
        if path is None or self._loading_file:
            event.ignore()
            return
        event.acceptProposedAction()
        self.status_bar.clearMessage()
        # Let the drag finish and the source application release the drop before
        # the loader takes the GUI thread for the length of a cube read.
        QTimer.singleShot(0, lambda p=path: self._load_fits_from_path(p))

    def _load_fits_from_path(self, file_path, for_session=False, force_ext=None):
        """Load a FITS file, reporting progress in the status bar.

        The work itself is `_load_fits_from_path_impl`; this wrapper owns only
        the progress bar, so every way out of the loader — including the early
        returns for a cancelled extension picker or a binary table — restores
        the filename label.
        """
        if self._loading_file:
            print('A file is already loading — ignoring this request.')
            return
        self._load_progress_begin(file_path)
        try:
            return self._load_fits_from_path_impl(
                file_path, for_session=for_session, force_ext=force_ext)
        finally:
            self._load_progress_end()

    def _load_fits_from_path_impl(self, file_path, for_session=False, force_ext=None):
        """Load a FITS file from a path (shared by the Open dialog and session
        restore). When for_session=True, the observation-info extraction and
        the source-resolve popup are skipped because the caller restores
        df_obs from the saved session instead. `force_ext` loads that extension
        outright, skipping the multi-extension picker (used by session restore,
        which already knows which extension the session was built on)."""
        global FITS_HEADER, FITS_DATA, wavelengths, snr_map, spectrum
        if file_path:
            invalidate_snr_cache()
            self._load_progress(3, 'Opening file…')
            with fits.open(file_path) as hdul:
                # Which extension holds the data? Files routinely carry several
                # (JWST s3d: SCI/ERR/DQ; KCWI supercubes; …), so when more than
                # one is loadable the user picks instead of us guessing.
                cands = loadable_extensions(hdul)
                self._load_progress(10, 'Scanning extensions…')
                chosen = None
                if force_ext is not None:
                    chosen = next((c for c in cands if c['ext'] == int(force_ext)), None)
                    if chosen is None:
                        print(f'Extension {force_ext} is not loadable in '
                              f'{os.path.basename(file_path)} — falling back to the best guess.')
                if chosen is None and cands:
                    default = min(cands, key=lambda c: c['rank'])
                    if len(cands) > 1 and force_ext is None and not for_session:
                        chosen = self._choose_fits_extension(file_path, cands, default)
                        if chosen is None:
                            print('Open cancelled at the extension picker.')
                            return
                    else:
                        chosen = default

                # Nothing HyperCube can ingest (e.g. a 2-D image)? Refuse BEFORE
                # touching any state. The old fallback installed whatever the
                # primary HDU held as FITS_DATA, so a 2-D image replaced the open
                # cube and the next white-light redraw crashed the app.
                if chosen is None and not self._fallback_hdu_usable(hdul):
                    self._refuse_unloadable_fits(file_path, hdul)
                    return

                self._load_progress(18, 'Reading data…')
                self.fits_path = file_path
                self.fits_ext = 0
                self.fits_header = None
                self.fits_data = None
                self.is_1d_spectrum = False
                self.is_bintable = False
                self.is_3d_cube = False
                self.column_names = []
                self.has_explicit_wavelengths = False
                self._tab_wavelengths = None
                self._source_coords = None   # target RA/Dec belongs to the cube
                set_wave_unit('A')

                if chosen is not None:
                    ext = chosen['ext']
                    data = hdul[ext].data
                    # An image extension inherits whatever metadata (spectral
                    # WCS, OBJECT, REDSHIFT) it does not state itself from the
                    # primary header, which is where MEF files usually keep it.
                    # Table headers are left alone — their keywords describe the
                    # table's own columns.
                    header = hdul[ext].header
                    if ext != 0 and chosen['kind'] != 'bintable':
                        self._load_progress(28, 'Merging the primary header…')
                        header = _inherit_primary_cards(header, hdul[0].header)
                    # Spitzer IRS (CUBISM/SIMLA) cubes tabulate the spectral
                    # axis in a table extension (CTYPE3 = 'WAVE-TAB'): resolve
                    # it into a plain linear axis before anything reads CRVAL3.
                    # Spitzer IRS cubes also carry the raw frames' SIP cards,
                    # which a 3-D WCS cannot take.
                    if chosen['kind'] == 'cube':
                        try:
                            header, self._tab_wavelengths, _notes = \
                                hct.normalise_cube_header(header, hdul)
                            for _n in _notes:
                                print(f'Cube header: {_n}')
                        except Exception as e:
                            print(f'Warning: could not normalise the cube header ({e}).')
                        set_wave_unit(wave_unit_from_header(header, 3))
                        print(f'Spectral unit: {wave_unit_name()}')
                    elif chosen['kind'] == '1d':
                        set_wave_unit(wave_unit_from_header(header, 1))
                    self.fits_header = header
                    self.fits_data = data
                    self.fits_ext = ext
                    self._load_progress(40)
                    print(f"Loading extension {ext} ({chosen['name']}): "
                          f"{_extension_type_label(chosen)} {chosen['shape']}")

                    if chosen['kind'] == 'bintable':
                        self.is_bintable = True
                        spectrum = data
                        self.is_1d_spectrum = True
                        self.column_names = [header.get(f'TTYPE{i}') for i in range(1, header.get('TFIELDS', 0)+1)]
                        if any(col and 'wave' in col.lower() for col in self.column_names):
                            self.has_explicit_wavelengths = True

                    elif chosen['kind'] == '1d':
                        spectrum = data
                        self.is_1d_spectrum = True
                        self.has_explicit_wavelengths = True
                        if any(key in header for key in ['CRVAL1', 'CDELT1', 'CD1_1']):
                            wavelengths = self._construct_wavelengths_from_header()

                    else:  # 3D/4D cube
                        self.is_3d_cube = True

                        # For ALMA-style cubes (1, nchan, ny, nx)
                        if data.ndim == 4 and data.shape[0] == 1:  # Stokes axis
                            self.fits_data = data[0]  # Remove stokes dimension

                        # Generate wavelength array from header
                        if header.get('CTYPE3', '').startswith(('FREQ','VELO','VRAD','WAVE')):
                            wavelengths = self._construct_wavelengths_from_header(axis=3)
                            self.has_explicit_wavelengths = True

                # Fallback to primary extension
                if self.fits_header is None:
                    print("No valid extension found, defaulting to primary.")
                    self.fits_header = hdul[0].header
                    self.fits_data = hdul[0].data if hdul[0].data is not None else hdul[1].data
                    if self.fits_data.ndim == 1:
                        self.is_1d_spectrum = True
                        if any(key in self.fits_header for key in ['CRVAL1', 'CDELT1', 'CD1_1']):
                            self.has_explicit_wavelengths = True

                FITS_HEADER = self.fits_header
                FITS_DATA = self.fits_data
                sync_selfsky_file_state(FITS_HEADER)

                # Handle different data types
                if self.is_bintable:
                    print("Binary table detected - showing column selection")
                    self.show_column_selection_dialog()
                    return
                    
                elif self.is_1d_spectrum:
                    self._load_progress(55, 'Preparing the spectrum…')
                    print("1D spectrum detected")
                    if not self.has_explicit_wavelengths:
                        print("Warning: No wavelength info found - using pixel indices")
                        wavelengths = np.arange(len(FITS_DATA))
                    self.process_1d_spectrum()
                    
                elif self.is_3d_cube:
                    print(f"{FITS_DATA.ndim}D cube detected")
                    if FITS_DATA.ndim == 3:  # (nchan, ny, nx)
                        self._load_progress(55, 'Collapsing the cube…')
                        self.process_3d_cube()
                        self._load_progress(80)
                        # For 3D cubes, create field selection dialog
                    #     self.column_names = ['Flux']  # Default name
                    #     self.show_column_selection_dialog()
                    # else:
                    #     self.process_3d_cube()
    
                # Measurement errors: look for a variance / error / inverse-
                # variance cube for this file. Silent — it prints what it found
                # and falls back to the empirical estimator, never blocks ingest.
                self._load_progress(85, 'Looking for measurement errors…')
                self.detect_measurement_errors()
                self._load_progress(93, 'Reading observation info…')

                # Extract observation info (skipped on session restore — the
                # session supplies df_obs and we don't want the NED popup).
                if for_session:
                    self._set_data_loaded_actions_enabled(True)
                    if hasattr(self, 'bkg_image_btn'):
                        self.bkg_image_btn.setEnabled(True)
                else:
                    self.extract_observation_info()
                self._load_progress(100)

    @staticmethod
    def _fallback_hdu_usable(hdul):
        """Would the primary-HDU fallback get a spectrum (1-D) or a cube (3-D,
        or 4-D with a single Stokes plane)? Anything else cannot be shown."""
        try:
            data = hdul[0].data if hdul[0].data is not None else (
                hdul[1].data if len(hdul) > 1 else None)
        except Exception:
            return False
        nd = getattr(data, 'ndim', 0)
        return nd in (1, 3) or (nd == 4 and data.shape[0] == 1)

    def _refuse_unloadable_fits(self, file_path, hdul):
        """Explain why a FITS file was not opened; the current data stay loaded."""
        parts = []
        for i, hdu in enumerate(hdul):
            shape = getattr(hdu, 'shape', None) or ()
            name = str(hdu.name or ('PRIMARY' if i == 0 else f'EXT{i}'))
            parts.append(f'  [{i}] {name}: '
                         + (f'{len(shape)}-D image {tuple(shape)}' if shape else 'no data'))
        has_2d = any(len(getattr(h, 'shape', ()) or ()) == 2 for h in hdul)
        msg = (f'{os.path.basename(file_path)} has no spectrum or data cube that '
               f'HyperCube can open:\n\n' + '\n'.join(parts[:12])
               + ('\n  …' if len(parts) > 12 else '')
               + ('\n\nIt holds 2-D images. To show one behind the cube, add it as a '
                  'Sky Layer instead (Cube → Background Image… → Local FITS).' if has_2d else '')
               + '\n\nNothing was changed: the data already open stay loaded.')
        print(f'Not opened: {os.path.basename(file_path)} — no spectrum or cube.')
        QMessageBox.warning(self, 'Cannot open this FITS file', msg)

    def _choose_fits_extension(self, file_path, cands, default):
        """Ask which extension of a multi-extension file to load.

        `cands` is `loadable_extensions()` output in file order and `default`
        the best guess (pre-selected). Returns the chosen candidate dict, or
        None if the user cancelled — in which case nothing is loaded.
        """
        dlg = QDialog(self)
        dlg.setWindowTitle('Select FITS Extension')
        dlg.setMinimumWidth(ui_px(620))
        lay = QVBoxLayout(dlg)

        head = QLabel(f'<b>{os.path.basename(file_path)}</b> contains '
                      f'{len(cands)} loadable extensions.')
        lay.addWidget(head)
        blurb = QLabel('Choose the one to load as the science data. Everything '
                       'downstream — the map, the spectra and the fit — uses this '
                       'extension;\nerror / variance extensions belong in '
                       '"Measurement Errors…" instead.')
        blurb.setStyleSheet(f'color: gray; {ui_font_css("small")}')
        lay.addWidget(blurb)

        cols = ['Ext', 'Name', 'Type', 'Dimensions', 'Units']
        table = QtWidgets.QTableWidget(len(cands), len(cols), dlg)
        table.setHorizontalHeaderLabels(cols)
        table.verticalHeader().setVisible(False)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        for row, c in enumerate(cands):
            shape = ' × '.join(str(v) for v in c['shape']) or '—'
            for col, text in enumerate((str(c['ext']), c['name'],
                                        _extension_type_label(c), shape,
                                        str(c['bunit']) or '—')):
                item = QtWidgets.QTableWidgetItem(text)
                item.setData(Qt.UserRole, row)
                table.setItem(row, col, item)
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        table.setMinimumHeight(ui_px(160))
        lay.addWidget(table)

        default_row = cands.index(default)
        table.selectRow(default_row)

        btns = QHBoxLayout()
        btns.addStretch()
        cancel_btn = QPushButton('Cancel')
        load_btn = QPushButton('Load')
        load_btn.setDefault(True)
        btns.addWidget(cancel_btn)
        btns.addWidget(load_btn)
        lay.addLayout(btns)

        cancel_btn.clicked.connect(dlg.reject)
        load_btn.clicked.connect(dlg.accept)
        # Double-clicking a row loads it straight away.
        table.doubleClicked.connect(dlg.accept)

        if dlg.exec_() != QDialog.Accepted:
            return None
        rows = table.selectionModel().selectedRows()
        row = rows[0].row() if rows else default_row
        return cands[row]

    def detect_measurement_errors(self):
        """Find this cube's 1σ measurement errors, silently.

        Looks for a variance / error / inverse-variance extension in the science
        file, then for a sidecar file next to it (KCWI `*_vcubes.fits`, `*_err`,
        …). Anything not found or not usable simply leaves the empirical
        (line-free continuum) estimator in charge — the fit always has a noise
        model. The user can override the choice from "Measurement Errors…".
        """
        set_error_cube(None, {'mode': 'empirical',
                              'source': HyperCube_Noise.SRC_EMPIRICAL})
        if FITS_DATA is None or getattr(FITS_DATA, 'ndim', 0) not in (1, 3):
            return
        path = getattr(self, 'fits_path', None)
        try:
            spec = HyperCube_Noise.detect(path, FITS_DATA.shape,
                                          getattr(self, 'fits_ext', 0))
            if spec is None:
                print('Measurement errors: no variance/error cube found — using '
                      'the empirical line-free-continuum estimate (DER_SNR).')
                return
            self.apply_error_cube_spec(spec, announce=True)
        except Exception as e:
            print(f'Measurement errors: {e}\n  → falling back to the empirical estimate.')

    def apply_error_cube_spec(self, spec, announce=False):
        """Load the σ cube described by `spec` and install it. Raises on failure
        (the caller decides whether to warn or fall back silently)."""
        sigma, info = HyperCube_Noise.load_sigma(spec, FITS_DATA.shape)
        # Keep the errors on the same flux scale as the cube itself.
        try:
            fscale = np.float64(self.fluxscalefactor)
        except (TypeError, ValueError):
            fscale = 1.0
        if np.isfinite(fscale) and fscale != 1.0:
            sigma = sigma * fscale
        set_error_cube(sigma, info)
        if announce:
            print(f"Measurement errors: {info['source']} "
                  f"({100 * info.get('good_fraction', 0):.1f}% usable pixels)")
        return info

    # ── Session save / restore ────────────────────────────────────────────────

    def save_session(self):
        """Pickle the entire tool state to a .hcsession file so the user can
        close HyperCube and later resume exactly where they left off."""
        global df_obs, df, df_cont, df_fit, fit_results, snr_map, snr_value, wavelengths
        global base_df_cont, base_df, spaxel_overrides, df_stellar, STELLAR_CACHE
        if not getattr(self, 'fits_path', None):
            QMessageBox.warning(self, 'Save Session',
                                'Open a FITS cube before saving a session.')
            return
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(
            self, 'Save Session', '',
            'HyperCube Session (*.hcsession);;All Files (*)', options=options)
        if not file_path:
            return
        if not file_path.endswith('.hcsession'):
            file_path += '.hcsession'
        try:
            self.save_session_to(file_path)
        except Exception as e:
            QMessageBox.critical(self, 'Save Session', f'Failed to save session:\n{e}')
            return
        QMessageBox.information(self, 'Save Session',
                               f'Session saved to:\n{os.path.basename(file_path)}')

    def save_session_to(self, file_path):
        """Write the session to `file_path` (no dialogs; raises on failure).
        The File menu's Save Session and the agent's save_session tool both
        come through here."""
        global df_obs, df, df_cont, df_fit, fit_results, snr_map, snr_value, wavelengths
        global base_df_cont, base_df, spaxel_overrides, df_stellar, STELLAR_CACHE
        # Cube display state
        cube = {
            'zoom_level': getattr(self, '_cube_zoom_level', 1.0),
            'rotation':   getattr(self, '_cube_rotation', 0),
            'flip_h':     getattr(self, '_cube_flip_h', False),
            'flip_v':     getattr(self, '_cube_flip_v', False),
        }
        for attr, key in (('cube_cmap_combo', 'cmap'),
                          ('scale_combo', 'scale'),
                          ('stretch_combo', 'stretch')):
            combo = getattr(self, attr, None)
            if combo is not None:
                cube[key] = combo.currentText()
        if getattr(self, 'ax', None) is not None:
            cube['xlim'] = list(self.ax.get_xlim())
            cube['ylim'] = list(self.ax.get_ylim())

        # Sky layers: the whole stack with its pixel data, so a session reopens
        # offline exactly as saved (HyperCube_Sky.LayerStack.to_session).
        sky_layers = self.sky.to_session()

        # Matplotlib artist references (lineactor / curveactor columns) cannot
        # be pickled; drop them. The rebuild path recreates the actors on load,
        # exactly as the CSV Load Fit path does.
        def _strip_actors(d):
            if not isinstance(d, pd.DataFrame):
                return d
            d = d.copy()
            for col in d.columns:
                if 'actor' in str(col).lower():
                    d[col] = None
            return d

        session = {
            'version':           1,
            'fits_path':         self.fits_path,
            'fits_ext':          getattr(self, 'fits_ext', 0),
            'df_obs':            _strip_actors(df_obs),
            'df':                _strip_actors(df),
            'df_cont':           _strip_actors(df_cont),
            'df_fit':            _strip_actors(df_fit),
            'fit_results':       fit_results,
            'snr_map':           snr_map,
            'snr_value':         snr_value,
            'snr_formula':       _SNR_FORMULA_VERSION,
            'show_snr_contour':  bool(getattr(self, '_show_snr_contour', False)),
            'wavelengths':       wavelengths,
            'current_spaxel':    getattr(self, 'current_spaxel', None),
            'init_guess_spaxel': getattr(self, '_init_guess_spaxel', None),
            'cube':              cube,
            'sky_layers':        sky_layers,
            # Per-spaxel model overrides + locked schema template
            'base_df_cont':      _strip_actors(base_df_cont),
            'base_df':           _strip_actors(base_df),
            'spaxel_overrides':  {k: {'df_cont': _strip_actors(v['df_cont']),
                                      'df': _strip_actors(v['df'])}
                                  for k, v in spaxel_overrides.items()},
            # Stellar (pPXF) results + optimal-template cache
            'df_stellar':        _strip_actors(df_stellar),
            'stellar_cache':     STELLAR_CACHE,
            'stellar_baselines': STELLAR_BASELINES,
            # Measurement errors: store the *spec*, not the array — the cube is
            # reloaded from disk on restore. None ⇒ the empirical estimator.
            'error_spec':        ({k: ERROR_INFO.get(k)
                                   for k in ('mode', 'path', 'ext', 'kind', 'label')}
                                  if ERROR_CUBE is not None else None),
            # Self-sky: store the MASK plus the parameters, never the corrected
            # cube. The mask is ~13 kB against ~150 MB for the cube, and storing
            # the resolved boolean (rather than the recipe that built it) means a
            # fit-derived mask restores exactly without needing the fit back.
            'selfsky_spec':      ({'mask': SELFSKY_MASK,
                                   'statistic': SELFSKY_RESULT.statistic,
                                   'mode': SELFSKY_RESULT.mode,
                                   'n_col_blocks': max(len(SELFSKY_RESULT.col_edges) - 1, 1),
                                   'sources': list(SELFSKY_RESULT.mask_sources)}
                                  if selfsky_active() else None),
        }
        with open(file_path, 'wb') as f:
            pickle.dump(session, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f'Session saved: {file_path}')
        return file_path

    def load_session(self):
        """Restore a previously saved .hcsession: reopen the cube, restore all
        dataframes and display/background settings, and rebuild the fit panel."""
        global df_obs, df, df_cont, df_fit, fit_results, snr_map, snr_value, wavelengths, viewing_fit
        global base_df_cont, base_df, spaxel_overrides, df_stellar, STELLAR_CACHE
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(
            self, 'Load Session', '',
            'HyperCube Session (*.hcsession);;All Files (*)', options=options)
        if not file_path:
            return
        try:
            with open(file_path, 'rb') as f:
                session = pickle.load(f)
        except Exception as e:
            QMessageBox.critical(self, 'Load Session', f'Failed to read session:\n{e}')
            return

        # 1) Reopen the cube (by path; the array itself is not stored).
        cube_path = session.get('fits_path')
        if not cube_path or not os.path.exists(cube_path):
            QMessageBox.critical(
                self, 'Load Session',
                f'The cube file referenced by this session was not found:\n{cube_path}')
            return
        try:
            # The session recorded which extension it was built on — reload that
            # one directly instead of re-guessing (or prompting) at restore.
            self._load_fits_from_path(cube_path, for_session=True,
                                      force_ext=session.get('fits_ext'))
        except Exception as e:
            QMessageBox.critical(self, 'Load Session', f'Failed to reopen cube:\n{e}')
            return

        # Restore the measurement-error choice (ingest already ran detection;
        # an explicit saved choice overrides whatever it found).
        if 'error_spec' in session:
            _espec = session.get('error_spec')
            if _espec is None:
                set_error_cube(None, {'mode': 'empirical',
                                      'source': HyperCube_Noise.SRC_EMPIRICAL})
            else:
                try:
                    self.apply_error_cube_spec(_espec, announce=True)
                except Exception as e:
                    print(f'Session: measurement errors could not be restored ({e}); '
                          'using the empirical estimate.')
                    set_error_cube(None, {'mode': 'empirical',
                                          'source': HyperCube_Noise.SRC_EMPIRICAL})

        # 1b) Self-sky: rebuild the correction from the stored mask.
        _sspec = session.get('selfsky_spec')
        if _sspec is not None and SELFSKY_IN_FILE is not None:
            # The session predates "Write to FITS": the file on disk already
            # holds this subtraction, and re-applying it would subtract twice.
            print('Session: self-sky NOT re-applied — the FITS file already has a '
                  f"subtraction written into it ({SELFSKY_IN_FILE.get('HCSKYDAT', '')}).")
            _sspec = None
        if _sspec is not None and FITS_DATA is not None:
            try:
                _res = hcss.build_sky(FITS_DATA, _sspec['mask'],
                                      statistic=_sspec['statistic'],
                                      mode=_sspec['mode'],
                                      n_col_blocks=_sspec.get('n_col_blocks',
                                                              hcss.DEFAULT_COL_BLOCKS),
                                      mask_sources=tuple(_sspec.get('sources', ())))
                _corr = hcss.apply_sky(FITS_DATA, _res)
                _sig = hcss.propagate_sky_variance(ERROR_CUBE, _res, np.shape(FITS_DATA))
                apply_selfsky(_corr, _sig, _res, _sspec['mask'],
                              {'selfsky_applied': True,
                               'selfsky_statistic': _res.statistic,
                               'selfsky_mode': _res.mode,
                               'selfsky_n_mask': _res.n_mask,
                               'selfsky_sources': ' AND '.join(_res.mask_sources),
                               'selfsky_fallback_cols': len(_res.fallback_cols)})
                self.fits_data = FITS_DATA
                print(f'Session: self-sky restored — {_res.describe()}')
            except Exception as e:
                # Never leave a half-applied correction: a cube that is partly
                # corrected is worse than one that is not corrected at all.
                revert_selfsky()
                print(f'Session: self-sky could NOT be restored ({e}); '
                      'the cube is uncorrected.')

        # 2) Restore the analysis dataframes / globals.
        df_obs      = session.get('df_obs', df_obs)
        df          = session.get('df', df)
        df_cont     = session.get('df_cont', df_cont)
        df_fit      = session.get('df_fit', df_fit)
        fit_results = session.get('fit_results', fit_results)
        if session.get('snr_map') is not None:
            # A map written under an older S/N definition would silently gate
            # the fit by numbers this build no longer produces. Drop it and let
            # the next S/N pass rebuild it rather than restore it.
            if session.get('snr_formula', 1) == _SNR_FORMULA_VERSION:
                snr_map = session['snr_map']
            else:
                # Leave the open-gate map the cube load just installed rather
                # than clearing it: `snr_map` is indexed unguarded by the fit
                # loops, so None would crash them.
                print('Session S/N map was built by an older definition of S/N '
                      '(no continuum subtraction) — discarding it; recompute the '
                      'S/N map to re-apply a mask.')
                invalidate_snr_cache()
        snr_value   = session.get('snr_value', snr_value)
        # Restore the contour preference *and* the toggle's own state, so the
        # button does not disagree with what is on the image.
        self.set_snr_contour_visible(bool(session.get('show_snr_contour', False)))
        if session.get('wavelengths') is not None:
            wavelengths = session['wavelengths']
        if session.get('current_spaxel') is not None:
            self.current_spaxel = session['current_spaxel']
        if session.get('init_guess_spaxel') is not None:
            self._init_guess_spaxel = session['init_guess_spaxel']
        # Restore the per-spaxel model overrides + base template (if present).
        base_df_cont = session.get('base_df_cont', None)
        base_df      = session.get('base_df', None)
        spaxel_overrides = session.get('spaxel_overrides', {}) or {}
        df_stellar = session.get('df_stellar', pd.DataFrame({}))
        if df_stellar is None:
            df_stellar = pd.DataFrame({})
        STELLAR_CACHE = session.get('stellar_cache', {}) or {}
        STELLAR_BASELINES.clear()
        STELLAR_BASELINES.update(session.get('stellar_baselines', {}) or {})
        # Back-compat: older sessions keyed the stellar cache by (x, y). The cache
        # is now keyed by (x, y, region_ID). If exactly one stellar region exists,
        # migrate the 2-tuple keys onto it; otherwise drop the ambiguous entries.
        if any(isinstance(k, tuple) and len(k) == 2 for k in STELLAR_CACHE):
            _srids = ([] if not (isinstance(df_cont, pd.DataFrame) and 'cont_type' in df_cont.columns)
                      else [int(np.int64(r)) for r in df_cont.loc[df_cont['cont_type'] == 'stellar', 'region_ID']])
            _lone = _srids[0] if len(_srids) == 1 else None
            STELLAR_CACHE = {
                ((k[0], k[1], _lone) if (isinstance(k, tuple) and len(k) == 2) else k): v
                for k, v in STELLAR_CACHE.items()
                if not (isinstance(k, tuple) and len(k) == 2 and _lone is None)
            }
        self._edit_spaxel = None  # never resume mid-edit

        # 3) Ensure the Fit Parameters dock exists and is visible.
        if self.fit_params_dock is None:
            self.toggle_fit_params_dock()       # creates and leaves it open
        elif not self.fit_params_dock.isVisible():
            self.fit_params_dock.show()
            self.open_fit_params_button.setText("▼  Workbench · Fit Parameters")

        # 3b) Display a spectrum so spectrum_ax exists before the fit overlays
        #     are drawn (rebuild_plot plots onto spectrum_ax). On a fresh
        #     session load no spaxel has been clicked yet, so create it here.
        disp_xy = None
        if isinstance(df_fit, pd.DataFrame) and len(df_fit) > 0:
            try:
                disp_xy = (int(df_fit.iloc[0]['spaxel_x']), int(df_fit.iloc[0]['spaxel_y']))
            except Exception:
                disp_xy = None
        if disp_xy is None and session.get('current_spaxel') is not None:
            disp_xy = tuple(session['current_spaxel'])
        if disp_xy is None and FITS_DATA is not None and getattr(FITS_DATA, 'ndim', 0) == 3:
            disp_xy = (FITS_DATA.shape[2] // 2, FITS_DATA.shape[1] // 2)
        if disp_xy is not None and self.fits_data is not None and not self.is_1d_spectrum:
            try:
                self.current_spaxel = disp_xy
                self.update_spectrum_panel(self.get_spectrum_at_spaxel(disp_xy[0], disp_xy[1]))
                if hasattr(self, 'red_rect') and self.red_rect is not None:
                    self._place_spaxel_box(self.red_rect, disp_xy[0], disp_xy[1])
                    self.red_rect.set_visible(True)
            except Exception as e:
                print(f'Session: spectrum display issue: {e}')

        # 3c) Rebuild the fit-params frames + overlays from the restored data.
        if self.fit_params_window is not None:
            self.fit_params_window.rebuild_fit_panel(show_fit=True)

        # 4) Apply cube display settings.
        cube = session.get('cube', {}) or {}
        self._cube_rotation = cube.get('rotation', 0)
        self._cube_flip_h   = cube.get('flip_h', False)
        self._cube_flip_v   = cube.get('flip_v', False)
        for attr, key in (('scale_combo', 'scale'),
                          ('stretch_combo', 'stretch'),
                          ('cube_cmap_combo', 'cmap')):
            combo = getattr(self, attr, None)
            if combo is not None and key in cube:
                combo.blockSignals(True)
                combo.setCurrentText(cube[key])
                combo.blockSignals(False)
        # Carry the colormap through the redraw (draw_image reads _last_cmap).
        if 'cmap' in cube:
            self._last_cmap = cube['cmap']
        # Redraw with the restored transform + scale/stretch + colormap.
        try:
            if self._cube_rotation or self._cube_flip_h or self._cube_flip_v:
                self._cube_redraw_transformed()
            else:
                self._cube_redraw_with_current_settings()
        except Exception as e:
            print(f'Session: cube redraw issue: {e}')

        # 5) Restore the sky layers. Sessions saved before Sky Layers carry one
        #    `bkg` dict; it becomes a single layer with the same settings.
        if session.get('sky_layers'):
            self.sky = hcsky.LayerStack.from_session(session['sky_layers'])
        else:
            self.sky = hcsky.LayerStack.from_legacy_background(session.get('bkg'))
        self.__dict__.pop('_sky_display_cache', None); self.__dict__.pop('_sky_pixels_cache', None)
        self._sky_selected = 'cube'
        if hasattr(self, 'cube_opacity_slider'):
            self.cube_opacity_slider.blockSignals(True)
            self.cube_opacity_slider.setValue(int(round(self.sky.cube.opacity * 100)))
            self.cube_opacity_slider.blockSignals(False)
        self._render_sky_layers()
        self._sky_refresh_rows()

        # 6) Restore the exact viewport last (after all redraws).
        if getattr(self, 'ax', None) is not None and 'xlim' in cube and 'ylim' in cube:
            self.ax.set_xlim(cube['xlim'])
            self.ax.set_ylim(cube['ylim'])
            self._cube_zoom_level = cube.get('zoom_level', getattr(self, '_cube_zoom_level', 1.0))
            try:
                self._sync_zoom_combo()
                self._cube_update_scrollbars()
            except Exception:
                pass
            self.canvas.draw_idle()

        print(f'Session loaded: {file_path}')
        QMessageBox.information(self, 'Load Session',
                               f'Session restored from:\n{os.path.basename(file_path)}')

    def show_column_selection_dialog(self):
        """Create a dialog for selecting wavelength and flux columns from bintable"""
        dialog = QDialog(self)
        dialog.setWindowTitle("Select Table Columns")
        dialog.setMinimumWidth(ui_px(500))  # Slightly wider for better button spacing
        
        layout = QVBoxLayout()
        info_label = QLabel("This FITS file contains multiple columns. Please select:")
        info_label.setStyleSheet("font-weight: bold; margin-bottom: 10px;")
        layout.addWidget(info_label)
        
        # Wavelength selection
        wave_group = QGroupBox("Select Wavelength Vector")
        wave_group.setStyleSheet("QGroupBox { font-weight: bold; }")
        wave_layout = QVBoxLayout()
        wave_layout.setSpacing(10)
        wave_layout.setContentsMargins(10, 25, 10, 15)  # More vertical padding
        
        self.wave_buttons = []
        for i, name in enumerate(self.column_names):
            btn = QPushButton(name)
            btn.setCheckable(True)
            btn.setStyleSheet("""
                QPushButton {
                    padding: 5px;
                    border: 1px solid #888;
                    border-radius: 4px;
                    min-width: 80px;
                }
                QPushButton:checked {
                    background-color: lime;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #45a049;
                }
            """)
            btn.clicked.connect(lambda _, x=i: self.select_column(x, 'wave'))
            self.wave_buttons.append(btn)
            wave_layout.addWidget(btn)
        wave_group.setLayout(wave_layout)
        layout.addWidget(wave_group)
        
        # Flux selection
        flux_group = QGroupBox("Select Flux Vector")
        flux_group.setStyleSheet("QGroupBox { font-weight: bold; }")
        flux_layout = QVBoxLayout()
        flux_layout.setSpacing(10)
        flux_layout.setContentsMargins(10, 25, 10, 15)  # More vertical padding
        
        self.flux_buttons = []
        for i, name in enumerate(self.column_names):
            btn = QPushButton(name)
            btn.setCheckable(True)
            btn.setStyleSheet("""
                QPushButton {
                    padding: 5px;
                    border: 1px solid #888;
                    border-radius: 4px;
                    min-width: 80px;
                }
                QPushButton:checked {
                    background-color: lime;
                    font-weight: bold;
                }
                QPushButton:hover {
                    background-color: #45a049;
                }
            """)
            btn.clicked.connect(lambda _, x=i: self.select_column(x, 'flux'))
            self.flux_buttons.append(btn)
            flux_layout.addWidget(btn)
        flux_group.setLayout(flux_layout)
        layout.addWidget(flux_group)
        
        # Confirm button
        confirm_btn = QPushButton("Confirm Selection")
        confirm_btn.setStyleSheet("""
            QPushButton {
                padding: 8px;
                background-color: #4CAF50;
                color: white;
                font-weight: bold;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        confirm_btn.clicked.connect(lambda: self.finalize_bintable_selection(dialog))
        layout.addWidget(confirm_btn)
        
        dialog.setLayout(layout)
        dialog.exec_()
    
    def select_column(self, index, col_type):
        """Handle column selection (single selection per type)"""
        buttons = self.wave_buttons if col_type == 'wave' else self.flux_buttons
        for i, btn in enumerate(buttons):
            # Store current style to preserve other properties
            current_style = btn.styleSheet()
            if i == index:
                btn.setChecked(True)
                # Add the checked style while preserving other styles
                btn.setStyleSheet(current_style + """
                    QPushButton {
                        background-color: lime;
                        font-weight: bold;
                    }
                """)
            else:
                btn.setChecked(False)
                # Reset to base style
                btn.setStyleSheet("""
                    QPushButton {
                        padding: 5px;
                        border: 1px solid #888;
                        border-radius: 4px;
                        min-width: 80px;
                    }
                """)
    
    def finalize_bintable_selection(self, dialog):
        """Process selected columns and continue with file loading"""
        global wavelengths, FITS_DATA  # Declare globals
        
        try:
            # Get selected columns
            wave_idx = next((i for i, btn in enumerate(self.wave_buttons) if btn.isChecked()), -1)
            flux_idx = next((i for i, btn in enumerate(self.flux_buttons) if btn.isChecked()), -1)
            
            if wave_idx == -1 or flux_idx == -1:
                QMessageBox.warning(self, "Selection Error", 
                                  "Please select both wavelength and flux columns")
                return
            
            # Extract selected data - proper FITS binary table access
            
            # print(f'wavelength index selected: {wave_idx}')
            # print(f'flux index selected: {flux_idx}')
            wavelengths = self.fits_data[0][wave_idx]  # Direct column access
            flux = self.fits_data[0][flux_idx]
            
            # Update global data references
            FITS_DATA = flux
            self.process_1d_spectrum()
            self.extract_observation_info()
            
        except Exception as e:
            QMessageBox.critical(self, "Error", 
                               f"Failed to load selected columns:\n{str(e)}")
        finally:
            dialog.close()
    
    def _construct_wavelengths_from_header(self, axis=1):
        """Construct wavelength array from FITS header for given axis"""
        header = self.fits_header
        naxis = header[f'NAXIS{axis}']
        
        # Try standard WCS keywords
        crval = header.get(f'CRVAL{axis}')
        cdelt = header.get(f'CDELT{axis}')
        crpix = header.get(f'CRPIX{axis}', 1)
        
        if None not in (crval, cdelt):
            return crval + cdelt * (np.arange(naxis) + 1 - crpix)
        
        # Try CD matrix
        cd = header.get(f'CD{axis}_{axis}')
        if cd is not None:
            return crval + cd * (np.arange(naxis) + 1 - crpix)
        
        # Try PC matrix
        pc = header.get(f'PC{axis}_{axis}')
        if pc is not None and cdelt is not None:
            return crval + pc * cdelt * (np.arange(naxis) + 1 - crpix)
        
        # Fallback for frequency axes
        if header.get(f'CTYPE{axis}','').startswith('FREQ'):
            restfreq = header.get('RESTFRQ', header.get('RESTFREQ'))
            if restfreq is not None:
                return (1 - np.arange(naxis) * header.get('CDELT3', 1) / restfreq * 299792.458)
        
        print(f"Warning: No valid WCS found for axis {axis} - using pixel indices")
        return np.arange(naxis)
    
    
    
    def process_1d_spectrum(self):
        """Common processing for all 1D spectra"""
        global wavelengths, snr_map
        
        # Create dummy 2D array for visualization
        dummy_2d = np.tile(FITS_DATA, (10, 1)).T
        
        # Initialize dummy WCS and SNR map
        self.wcs = WCS(naxis=2)
        snr_map = np.zeros((10, 10))
        
        # Show the spectrum
        self.update_spectrum_panel(FITS_DATA)
    
    def process_3d_cube(self):
        """Processing for 3D cubes"""
        global wavelengths, snr_map

        self._spaxel_mask = None  # drop any mask from a previously-loaded cube
        self._spaxel_mask_saved = None
        # Sky layers are positioned in the previous cube's pixel grid: start
        # empty (a session restore installs its own stack after this load).
        self.sky = hcsky.LayerStack()
        self._sky_artists = []
        self.__dict__.pop('_sky_display_cache', None); self.__dict__.pop('_sky_pixels_cache', None)
        self._sky_selected = 'cube'
        self._sky_refresh_rows()
        self._sync_mask_hud()
        # Collapsing every channel into the white-light image is the long pole
        # of a cube load, so the bar is stepped across it rather than around it.
        self.draw_image(FITS_DATA, cmap='gray', scale='linear', from_fits=True)
        self._load_progress(72, 'Reading the WCS…')
        self.wcs = WCS(self.fits_header)
        self._load_progress(78, 'Building the spectral axis…')

        # Initialize SNR map
        _, nx, ny = FITS_DATA.shape
        snr_map = np.zeros((nx, ny)) + 1E8
        
        # Extract spectral axis info. A cube extension chosen by hand may carry
        # no spectral WCS at all (and none to inherit) — fall back to channel
        # indices rather than failing the load.
        spectral_sampling = FITS_HEADER.get('CDELT3', FITS_HEADER.get('CD3_3', 1))
        crval3 = FITS_HEADER.get('CRVAL3')
        tab_wl = getattr(self, '_tab_wavelengths', None)
        if tab_wl is not None and len(tab_wl) == FITS_DATA.shape[0]:
            wavelengths = np.asarray(tab_wl, dtype=float)
        elif crval3 is None:
            print('Warning: no CRVAL3 in this extension - using channel indices '
                  'for the spectral axis.')
            wavelengths = np.arange(FITS_DATA.shape[0])
        else:
            wavelengths = (crval3 +
                         spectral_sampling *
                         (np.arange(FITS_DATA.shape[0]) - FITS_HEADER.get('CRPIX3', 1) + 1))
    
    def extract_observation_info(self):
        """Extract common observation info"""
        global df_obs
        
        source_name = FITS_HEADER.get('OBJECT', '')

        def _first_hdr(keys):
            """Return the first present, numeric-parseable header value among keys."""
            for k in keys:
                if k in FITS_HEADER:
                    v = _safe_float(FITS_HEADER.get(k))
                    if np.isfinite(v):
                        return v
            return ''

        source_redshift = _first_hdr(['REDSHIFT', 'Z', 'ZSYS', 'REDSHIFT0'])

        # Resolving power: stated outright by almost no IFU cube, but implied by
        # the configuration every one of them records (grating + slicer, or
        # channel + band). Derived rather than left blank, because the pPXF path
        # silently falls back to R = 3000 and that biases sigma_*.
        global R_PROVENANCE, _R_FALLBACK_WARNED
        _R_FALLBACK_WARNED = False
        R_value, R_note = resolving_power_from_header(FITS_HEADER, wavelengths)
        if R_value:
            resolving_power = int(round(R_value))
            R_PROVENANCE = R_note
            print(f'Resolving power: R ≈ {resolving_power} — {R_note}. '
                  f'Nominal for the configuration; edit the R button to override.')
        else:
            resolving_power = ''
            R_PROVENANCE = ''
            print(f'Resolving power: {R_note} — leaving it blank. '
                  f'Set it with the R button (pPXF assumes 3000 without it).')

        df_obs.loc[0] = [source_name, source_redshift, resolving_power]
        print("FITS file loaded successfully!")
        self._set_data_loaded_actions_enabled(True)
        if self.fit_params_window is not None:
            self.fit_params_window.sync_obs_buttons()
        for b in getattr(self, '_xform_buttons', []):
            b.setEnabled(True)
        self._sb_file.setText(os.path.basename(getattr(self, 'fits_path', '') or ''))
        # Prompt user to confirm / resolve the source name from NED
        # Use QTimer to let the main window finish painting before showing the dialog
        from PyQt5.QtCore import QTimer
        QTimer.singleShot(300, self._prompt_source_on_load)



    def _prompt_source_on_load(self):
        """Show the source information dialog after a FITS file is loaded.
        If FitParamsWindow is open, delegate to it; otherwise call standalone version.
        """
        if self.fit_params_window is not None:
            self.fit_params_window._show_source_dialog()
        else:
            # Build a minimal standalone dialog matching FitParamsWindow._show_source_dialog
            global df_obs, FITS_HEADER
            current_name = str(df_obs.loc[0, 'sourcename']) if len(df_obs) > 0 else ''
            dialog = QDialog(self)
            dialog.setWindowTitle('Source Information')
            dialog.setMinimumWidth(ui_px(420))
            layout = QVBoxLayout(dialog)
            layout.setSpacing(10)
            layout.addWidget(QLabel('Source name:'))
            name_edit = QLineEdit(current_name)
            name_edit.setPlaceholderText('e.g. NGC 1068')
            layout.addWidget(name_edit)
            coords_box = SourceCoordsBox(self, dialog)
            layout.addWidget(coords_box)
            resolve_name_btn  = QPushButton('Resolve name  (NED)')
            resolve_coord_btn = QPushButton('Resolve coordinates  (NED)')
            layout.addWidget(resolve_name_btn)
            layout.addWidget(resolve_coord_btn)
            status = QLabel(''); status.setWordWrap(True)
            layout.addWidget(status)
            btn_row = QHBoxLayout()
            ok_btn = QPushButton('OK'); ok_btn.setDefault(True)
            cancel_btn = QPushButton('Cancel')
            btn_row.addWidget(ok_btn); btn_row.addWidget(cancel_btn)
            layout.addLayout(btn_row)

            def _apply(ned_name, ned_z):
                # The user's name is authoritative. NED is consulted for the
                # MEASUREMENT (redshift), never to relabel the target: the
                # canonical identifier NED returns for "F01364-1042" may be
                # "2MASX J01385289-1027113", and silently substituting it breaks
                # every join the user has against their own catalogues, file
                # names and manifests. Adopt NED's name only when the user gave
                # none at all.
                user_name = name_edit.text().strip()
                label = user_name or ned_name
                name_edit.setText(label)
                df_obs.loc[0, 'sourcename'] = label
                df_obs.loc[0, 'redshift']   = ned_z
                # Enable the background image button now that source is resolved
                if hasattr(self, 'bkg_image_btn'):
                    self.bkg_image_btn.setEnabled(True)

            def _by_name():
                name = name_edit.text().strip()
                if not name: status.setText('Enter a name first.'); return
                status.setText(f'Querying NED for "{name}"...'); dialog.repaint()
                try:
                    from astroquery.ipac.ned import Ned
                    r = Ned.query_object(name)
                    ned_name = str(r['Object Name'][0])
                    ned_z    = float(r['Redshift'][0])
                    _apply(ned_name, ned_z)
                    status.setText(f'✓  z = {ned_z:.6f}   (NED matched: {ned_name})')
                except Exception as e:
                    status.setText(f'NED query failed: {e}')

            def _by_coords():
                resolve_coords_with_ned(coords_box, status, dialog, _apply)

            def _commit():
                df_obs.loc[0, 'sourcename'] = name_edit.text().strip()
                dialog.accept()

            resolve_name_btn.clicked.connect(_by_name)
            resolve_coord_btn.clicked.connect(_by_coords)
            ok_btn.clicked.connect(_commit)
            name_edit.returnPressed.connect(_commit)
            cancel_btn.clicked.connect(dialog.reject)
            dialog.exec_()

    def pixel_to_ra_dec(self, x, y):
        """Convert pixel coordinates (x, y) to RA, Dec using the WCS information from FITS header.
        Handles both 2D and 4D WCS (like ALMA data with Stokes parameter)."""
        
        # Ensure inputs are numpy arrays
        x = np.atleast_1d(x)
        y = np.atleast_1d(y)
        
        # Check WCS dimensionality
        if self.wcs.naxis == 4:
            # For 4D WCS (RA, Dec, Freq, Stokes) - ALMA case
            z = np.zeros_like(x)  # Frequency axis (use 0 or reference pixel)
            stokes = np.zeros_like(x)  # Stokes axis (I=0)
            ra, dec, _, _ = self.wcs.all_pix2world(x, y, z, stokes, 0)
        elif self.wcs.naxis == 3:
            # For 3D WCS (RA, Dec, Freq)
            z = np.zeros_like(x)  # Frequency axis
            ra, dec, _ = self.wcs.all_pix2world(x, y, z, 0)
        else:
            # Standard 2D WCS
            ra, dec = self.wcs.all_pix2world(x, y, 0)
        
        return ra, dec


    # Helper function to convert decimal to sexagesimal
    def decimal_to_sexagesimal(self, ra_dec, is_ra=True):
        """
        Convert decimal RA or Dec to sexagesimal format (RA: h:m:s, Dec: d:m:s).
        :param ra_dec: decimal RA or Dec.
        :param is_ra: True if it's RA (hours), False if it's Dec (degrees).
        :return: sexagesimal string.
        """
        if is_ra:
            # Convert RA from degrees to hours, minutes, seconds
            total_seconds = ra_dec * 3600.0 / 15.0  # RA in hours, 15 degrees per hour
        else:
            # Convert Dec from degrees to degrees, arcminutes, arcseconds
            total_seconds = ra_dec * 3600.0
    
        hours = int(total_seconds // 3600)
        minutes = int((total_seconds % 3600) // 60)
        seconds = total_seconds % 60
    
        if is_ra:
            return f"{hours:02}:{minutes:02}:{seconds:05.2f}"  # RA: h:m:s
        else:
            sign = '+' if ra_dec >= 0 else '-'
            degrees = abs(int(ra_dec))
            minutes = int((abs(ra_dec) * 60) % 60)
            seconds = (abs(ra_dec) * 3600) % 60
            return f"{sign}{degrees:02}:{minutes:02}:{seconds:05.2f}"  # Dec: ±d:m:s


    
    def _map_readout(self, x=None, y=None):
        """The overlay's value line: `z: <value under the cursor>`.

        Deliberately just "z" — the colorbar already carries the field's name
        and units, and repeating them here cost several characters of overlay
        for every map. Returns '' when no map is displayed, otherwise a string
        ending in a newline so callers can concatenate the coordinate block.

        Shown as `z: —` before the cursor is over a spaxel so the overlay does
        not change height as the pointer moves.
        """
        if not getattr(self, '_cbar_label', None):
            return ''
        vals = getattr(self, '_display_values', None)
        if x is not None and y is not None:     # original spaxel -> displayed pixel
            x, y = (int(round(v)) for v in self._cube_display_xy(x, y))
        if (x is not None and y is not None and vals is not None
                and getattr(vals, 'ndim', 0) == 2
                and 0 <= y < vals.shape[0] and 0 <= x < vals.shape[1]):
            v = vals[y, x]
            return f"z: {_fmt(v)}\n" if np.isfinite(v) else "z: —\n"
        return "z: —\n"

    def refresh_map_readout(self):
        """Put the z line back in the overlay without waiting for a mouse move."""
        if getattr(self, 'spaxel_info_text', None) is None:
            return
        try:
            self.spaxel_info_text.set_text(self._map_readout().rstrip('\n'))
            self.canvas.draw_idle()
        except Exception:
            pass

    def _cube_animated(self):
        """The hover artists drawn by blitting (see draw_image)."""
        ax = getattr(self, 'ax', None)
        return [a for a in (getattr(self, 'red_rect', None), getattr(self, 'spaxel_info_text', None),
                            getattr(self, '_sky_ring', None))
                if a is not None and a.axes is ax and a.get_animated()]

    def _on_cube_draw(self, _event=None):
        """After every full redraw: keep the picture without the hover artists
        as the blit background, then draw them on top."""
        if getattr(self.canvas.figure, '_hc_layout_pass', False):
            return          # a measuring pass (fit_axes_to_figure), not a real draw
        try:
            self._cube_bg = self.canvas.copy_from_bbox(self.canvas.figure.bbox)
        except Exception:
            self._cube_bg = None
        for a in self._cube_animated():
            if a.get_visible():
                a.axes.draw_artist(a)

    def _cube_blit_overlays(self):
        """Hover update: restore the saved background and draw only the spaxel
        box and readout — cost independent of the cube and sky layers. Falls
        back to a full redraw when there is no valid background yet."""
        bg = getattr(self, '_cube_bg', None)
        anim = self._cube_animated()
        if bg is None or not anim:
            self.canvas.draw_idle()
            return
        try:
            self.canvas.restore_region(bg)
            for a in anim:
                if a.get_visible():
                    a.axes.draw_artist(a)
            self.canvas.blit(self.canvas.figure.bbox)
        except Exception:
            self.canvas.draw_idle()

    def _layout_cube_figure(self):
        """Fit the cube image + its inset colorbar (and their labels) to the canvas."""
        ax = getattr(self, 'ax', None)
        if ax is None or ax.figure is not self.canvas.figure or not ax.images:
            return
        fit_axes_to_figure(self.canvas.figure, [ax],
                           lambda l, b, r, t: ax.set_position([l, b, r - l, t - b]))

    def set_spaxel_mask_enabled(self, on):
        """Switch the accepted spaxel mask on or off without discarding it.

        `_spaxel_mask_saved` is what Mask Spaxels accepted; `_spaxel_mask` is the
        mask in force (display + fit gate), None when off."""
        saved = getattr(self, '_spaxel_mask_saved', None)
        self._spaxel_mask = saved if (on and saved is not None) else None
        self._sync_mask_hud()
        if getattr(self, 'fits_data', None) is not None:
            self.redraw_current_image()

    def _sync_mask_hud(self):
        """Mask button: enabled when a mask was accepted, checked when it is on."""
        btn = getattr(self, 'mask_hud_btn', None)
        if btn is None:
            return
        btn.blockSignals(True)
        btn.setEnabled(getattr(self, '_spaxel_mask_saved', None) is not None)
        btn.setChecked(getattr(self, '_spaxel_mask', None) is not None)
        btn.blockSignals(False)

    def update_spaxel_overlay(self, x, y):
        """Update the RA/Dec/X/Y/N text overlay on the cube image and the
        status bar. Always called on mouse move."""
        if self.is_1d_spectrum:
            return
        ra, dec = self.pixel_to_ra_dec(x, y)
        ra_sexagesimal  = self.decimal_to_sexagesimal(ra[0],  is_ra=True)
        dec_sexagesimal = self.decimal_to_sexagesimal(dec[0], is_ra=False)
        n = self.get_spaxel_number(x, y)
        if hasattr(self, 'spaxel_info_text'):
            self.spaxel_info_text.set_text(
                f"{self._map_readout(x, y)}"
                f"RA  {ra_sexagesimal}\n"
                f"Dec {dec_sexagesimal}\n"
                f"X {x}   Y {y}   N {n}"
            )
            self._cube_blit_overlays()
        # Status bar
        if hasattr(self, '_sb_spaxel'):
            self._sb_spaxel.setText(f"Spaxel ({x}, {y})")
        if hasattr(self, '_sb_radec'):
            self._sb_radec.setText(f"RA {ra_sexagesimal}  Dec {dec_sexagesimal}")
        if hasattr(self, '_sb_snr'):
            try:
                snr_val = float(snr_map[y, x]) if (snr_map is not None and
                          snr_map.shape[0] > y and snr_map.shape[1] > x) else None
                self._sb_snr.setText(f"SNR {snr_val:.1f}" if snr_val is not None else "")
            except Exception:
                pass

    def update_buttons(self, x, y):
        """Refresh fit-result values in the Fit Parameters side panel for spaxel (x, y).
        Only called when fit_params_window exists."""
        # Only clear non-spectrum curves when NOT on the init-guess spaxel,
        # so interactive initial guesses persist while the user stays there.
        on_init_spaxel = (self._init_guess_spaxel is not None and
                          int(x) == self._init_guess_spaxel[0] and
                          int(y) == self._init_guess_spaxel[1])
        if not on_init_spaxel:
            for line in self.spectrum_ax.get_lines():
                if line.get_label() != "_child0":
                    line.remove()
            self.gaussian_component_lines.clear()
            self.spectrum_canvas.draw_idle()

        for region_ID in df_cont['region_ID'].astype(int).unique():
            show_init = on_init_spaxel  # redraw init curves when back on home spaxel
            self.rebuild_plot(region_ID, from_file=False,
                              show_init=show_init, show_fit=(not show_init), x=x, y=y)
        # Keep the stellar V/σ map button faces and residuals in sync with the hovered spaxel.
        if self.fit_params_window is not None:
            try:
                self.fit_params_window._refresh_stellar_map_buttons()
            except Exception:
                pass
        self._update_residual_panel()
        self._refresh_spectrum_hud()

    def get_spaxel_number(self, x, y):
        """Get the spaxel number for the given pixel coordinates."""
        return y

    def _spaxel_error_spectrum(self):
        """Return 1σ measurement error array for current_spaxel if available, else None."""
        if ERROR_CUBE is None or wavelengths is None:
            return None
        try:
            if self.is_1d_spectrum and ERROR_CUBE.ndim == 1 and len(ERROR_CUBE) == len(wavelengths):
                return np.asarray(ERROR_CUBE, dtype=float)
            if self.current_spaxel is not None and ERROR_CUBE.ndim == 3:
                cx, cy = int(self.current_spaxel[0]), int(self.current_spaxel[1])
                if 0 <= cy < ERROR_CUBE.shape[1] and 0 <= cx < ERROR_CUBE.shape[2]:
                    arr = np.asarray(ERROR_CUBE[:, cy, cx], dtype=float)
                    if len(arr) == len(wavelengths):
                        return arr
        except Exception:
            pass
        return None

    def _apply_spectrum_layout(self):
        """Adjust subplot positions depending on whether the residual strip is visible."""
        if not hasattr(self, 'spectrum_fig'):
            return
        show_res = bool(getattr(self, '_show_residuals', True)) and self.resid_ax is not None
        if show_res:
            self.resid_ax.set_visible(True)
            self.spectrum_ax.tick_params(labelbottom=False)
            self.spectrum_ax.set_xlabel("")
            self.resid_ax.set_xlabel(f"Wavelength [{wave_label()}]")

            def place(l, b, r, t):
                h = t - b
                rh, gap = 0.19 * h, 0.025 * h     # residual strip under the spectrum
                self.resid_ax.set_position([l, b, r - l, rh])
                self.spectrum_ax.set_position([l, b + rh + gap, r - l, h - rh - gap])
            axes = [self.spectrum_ax, self.resid_ax]
        else:
            if self.resid_ax is not None:
                self.resid_ax.set_visible(False)
            self.spectrum_ax.tick_params(labelbottom=True)
            self.spectrum_ax.set_xlabel(f"Wavelength [{wave_label()}]")

            def place(l, b, r, t):
                self.spectrum_ax.set_position([l, b, r - l, t - b])
            axes = [self.spectrum_ax]
        place(0.09, 0.11, 0.97, 0.96)          # until the canvas has a real size
        # Margins in pixels, so the Flux / ΔF / Wavelength labels are never cut.
        fit_axes_to_figure(self.spectrum_fig, axes, place)
        self._spec_layout_ylim = tuple(self.spectrum_ax.get_ylim())

    def set_residuals_visible(self, on):
        """Show or hide the Data − Model residual strip beneath the 1D spectrum."""
        self._show_residuals = bool(on)
        if getattr(self, 'resid_toggle_btn', None) is not None:
            self.resid_toggle_btn.blockSignals(True)
            self.resid_toggle_btn.setChecked(self._show_residuals)
            self.resid_toggle_btn.blockSignals(False)
        act = getattr(self, '_act_show_residuals', None)
        if act is not None:
            act.blockSignals(True)
            act.setChecked(self._show_residuals)
            act.blockSignals(False)
        self._apply_spectrum_layout()
        if hasattr(self, 'spectrum_canvas'):
            self._update_residual_panel()
            self.spectrum_canvas.draw_idle()

    def _update_residual_panel(self):
        """Update the Data − Model residual curve and ±1σ envelope inside active regions."""
        if getattr(self, 'resid_ax', None) is None or not getattr(self, '_show_residuals', True):
            return
        if wavelengths is None or not hasattr(self, 'spectrum_line'):
            return
        y_data = np.asarray(self.spectrum_line.get_ydata(), dtype=float)
        if y_data.size != len(wavelengths):
            return

        resid = np.full_like(y_data, np.nan, dtype=float)
        if isinstance(df_cont, pd.DataFrame) and 'lineactor' in df_cont.columns and len(df_cont) > 0:
            for _, crow in df_cont.iterrows():
                actor = crow.get('lineactor', None)
                if actor is None or not hasattr(actor, 'get_xdata'):
                    continue
                mx = np.asarray(actor.get_xdata(), dtype=float)
                my = np.asarray(actor.get_ydata(), dtype=float)
                if mx.size < 2 or actor not in self.spectrum_ax.lines:
                    continue
                x_lo, x_hi = float(np.nanmin(mx)), float(np.nanmax(mx))
                wmask = (wavelengths >= x_lo) & (wavelengths <= x_hi)
                if np.any(wmask):
                    order = np.argsort(mx)
                    interp_y = np.interp(wavelengths[wmask], mx[order], my[order])
                    resid[wmask] = y_data[wmask] - interp_y

        self.resid_line.set_data(wavelengths, resid)

        # Update ±1σ measurement-error band on resid_ax
        if getattr(self, '_resid_err_band', None) is not None:
            try:
                self._resid_err_band.remove()
            except Exception:
                pass
            self._resid_err_band = None

        err = self._spaxel_error_spectrum()
        if err is not None:
            e_clean = np.where(np.isfinite(err) & (err > 0), err, np.nan)
            if np.any(np.isfinite(e_clean)):
                self._resid_err_band = self.resid_ax.fill_between(
                    wavelengths, -e_clean, e_clean,
                    color='#64748b', alpha=0.20, step='mid', linewidth=0, zorder=1)

        # Auto-scale residual y-limits symmetrically around 0 within current xlim
        xlim = self.spectrum_ax.get_xlim()
        vis = (wavelengths >= xlim[0]) & (wavelengths <= xlim[1]) & np.isfinite(resid)
        if np.any(vis):
            span = float(np.nanpercentile(np.abs(resid[vis]), 98))
            if err is not None:
                evis = err[(wavelengths >= xlim[0]) & (wavelengths <= xlim[1])]
                evis = evis[np.isfinite(evis) & (evis > 0)]
                if evis.size:
                    span = max(span, float(np.nanmedian(evis)) * 2.5)
            span = span if (np.isfinite(span) and span > 0) else 1.0
            self.resid_ax.set_ylim(-span * 1.25, span * 1.25)
        elif err is not None:
            evis = err[np.isfinite(err) & (err > 0)]
            s = float(np.nanmedian(evis)) * 3.0 if evis.size else 1.0
            self.resid_ax.set_ylim(-s, s)

    def _refresh_spectrum_hud(self):
        """Update the Spectrum HUD header (spaxel coords, lock badge, rχ²_w, active tool pill)."""
        if getattr(self, 'spec_title_lbl', None) is None:
            return
        parts = []
        if self.is_1d_spectrum:
            parts.append("1D Spectrum")
        elif self.current_spaxel is not None:
            cx, cy = int(self.current_spaxel[0]), int(self.current_spaxel[1])
            parts.append(f"Spaxel ({cx}, {cy})")
            if self._edit_spaxel == (cx, cy):
                parts.append("✎ Editing")
            elif self.locked:
                parts.append("🔒 Locked")
            if isinstance(df_fit, pd.DataFrame) and len(df_fit) > 0 and 'spaxel_x' in df_fit.columns:
                frows = df_fit[(df_fit['spaxel_x'] == cx) & (df_fit['spaxel_y'] == cy)]
                if len(frows) > 0:
                    rcw = _safe_float(frows.iloc[0].get('rchisq_w', frows.iloc[0].get('rchisq', np.nan)))
                    if np.isfinite(rcw):
                        parts.append(f"rχ²_w = {rcw:.2f}")
        else:
            parts.append("Spectrum")
        self.spec_title_lbl.setText("  ·  ".join(parts))

        # Sync interactive tool pills
        pills = getattr(self, '_tool_pills', {})
        active_map = {
            'D': bool(getattr(self, 'drawing_line', False)),
            'S': bool(getattr(self, '_spline_drawing', False)),
            'P': bool(getattr(self, '_poly_drawing', False)),
            'G': bool(getattr(self, 'gaussian_active', False)),
            'C': bool(getattr(self, '_chanmap_active', False) or getattr(self, '_chanmap_locked', False)),
        }
        for k, btn in pills.items():
            btn.blockSignals(True)
            btn.setChecked(active_map.get(k, False))
            btn.blockSignals(False)

        # Sync lock button on Cube HUD
        lbtn = getattr(self, 'lock_hud_btn', None)
        if lbtn is not None:
            lbtn.blockSignals(True)
            lbtn.setChecked(bool(self.locked))
            if self.current_spaxel is not None and self.locked:
                lbtn.setText(f"🔒 ({int(self.current_spaxel[0])},{int(self.current_spaxel[1])})")
            elif self.locked:
                lbtn.setText("🔒 Locked")
            else:
                lbtn.setText("Hover [L]")
            lbtn.blockSignals(False)

    def _refresh_cube_hud(self):
        """Sync the Cube HUD map-switcher label, reset button, and Self-Sky badge."""
        mbtn = getattr(self, 'map_switcher_btn', None)
        rbtn = getattr(self, 'map_reset_btn', None)
        if mbtn is not None:
            is_wl = bool(getattr(self, '_last_from_fits', True)) or FITS_DATA is None
            lbl = getattr(self, '_cbar_label', '') or ''
            if is_wl or lbl.startswith('flux ['):
                mbtn.setText("Map: White Light ▾")
                if rbtn is not None:
                    rbtn.hide()
            else:
                mbtn.setText(f"Map: {lbl} ▾")
                if rbtn is not None:
                    rbtn.show()
        ss_lbl = getattr(self, 'selfsky_badge_lbl', None)
        if ss_lbl is not None:
            ss_lbl.setVisible(bool(selfsky_active() or SELFSKY_IN_FILE is not None))
        self._refresh_spectrum_hud()

    def _show_map_switcher_menu(self):
        """Popup menu on the Cube HUD Map Switcher pill for 1-click map switching."""
        menu = QMenu(self)
        wl = menu.addAction("White-Light Cube Image")
        wl.setEnabled(FITS_DATA is not None)
        wl.triggered.connect(self._show_white_light_image)
        fp = self.fit_params_window
        if fp is not None:
            menu.addSeparator()
            qa_sub = menu.addMenu("Quality Maps")
            for _qlabel, _qcol, _qcmap, _qcenter in fp.QUALITY_MAPS:
                qa = qa_sub.addAction(_qlabel)
                qa.triggered.connect(
                    lambda _c=False, c=_qcol, m=_qcmap, z=_qcenter, lb=_qlabel:
                    fp.show_quality_map(c, cmap=m, center_zero=z, label=lb))
            has_fit = isinstance(globals().get('df_fit'), pd.DataFrame) and len(df_fit) > 0
            if has_fit and isinstance(df, pd.DataFrame) and len(df) > 0:
                menu.addSeparator()
                for _, lrow in df.iterrows():
                    try:
                        lid = int(np.int64(lrow['Line_ID']))
                        rid = int(np.int64(lrow['region_ID']))
                        lname = str(lrow['Line_Name'])
                    except Exception:
                        continue
                    lsub = menu.addMenu(f"{lname}  (R{rid + 1})")
                    for _plbl, _pkey in (('Amplitude', 'Amp_fit'),
                                         (f'Centroid [{wave_label()}]', 'Centroid_fit'),
                                         ('Velocity [km/s]', 'v_fit'),
                                         ('Dispersion σ [km/s]', 'Sigma_fit')):
                        pa = lsub.addAction(_plbl)
                        pa.triggered.connect(
                            lambda _c=False, r=rid, k=f"{lid}~{_pkey}":
                            fp.on_fit_button_click(r, k))
            if isinstance(df_stellar, pd.DataFrame) and len(df_stellar) > 0 and 'cont_type' in df_cont.columns:
                sregs = df_cont[df_cont['cont_type'] == 'stellar']
                if len(sregs) > 0:
                    menu.addSeparator()
                    for _, srow in sregs.iterrows():
                        srid = int(np.int64(srow['region_ID']))
                        sname = str(srow.get('Continuum Name', f'R{srid + 1}'))
                        va = menu.addAction(f"Stellar V — {sname}")
                        va.triggered.connect(lambda _c=False, r=srid: fp._stellar_map('stellar_V', r))
                        sa = menu.addAction(f"Stellar σ — {sname}")
                        sa.triggered.connect(lambda _c=False, r=srid: fp._stellar_map('stellar_sigma', r))
        menu.exec_(self.map_switcher_btn.mapToGlobal(self.map_switcher_btn.rect().bottomLeft()))

    def _on_tool_pill_clicked(self, key_code, tip_text):
        """Surface on-spectrum guidance when a tool pill is clicked (or cancel active draw)."""
        if key_code == 'S' and getattr(self, '_spline_drawing', False):
            self._spline_finalize()
        elif key_code == 'P' and getattr(self, '_poly_drawing', False):
            self._poly_cancel()
        elif key_code == 'D' and getattr(self, 'drawing_line', False):
            self.drawing_line = False
            self._clear_spectrum_hint()
        else:
            if getattr(self, 'spectrum_ax', None) is not None:
                self._set_spectrum_hint(tip_text)
        self.setFocus()
        self._refresh_spectrum_hud()

    def update_spectrum_panel(self, spectrum):
        """Efficiently update the right panel to show the 1D spectrum, ±1σ band, and residuals."""
        if spectrum is not None:
            if not hasattr(self, 'spectrum_fig'):
                self.spectrum_fig = plt.Figure(figsize=(5, 4))
                self.spectrum_canvas = FigureCanvas(self.spectrum_fig)
                self.spectrum_ax = self.spectrum_fig.add_subplot(211)
                self.resid_ax = self.spectrum_fig.add_subplot(212, sharex=self.spectrum_ax)

                # _child0 MUST remain the first line on spectrum_ax so model-clear loops preserve it
                self.spectrum_line, = self.spectrum_ax.step([], [], lw=0.85, color='#f1f5f9', where='mid')

                apply_mpl_qss_style(self.spectrum_fig, self.spectrum_ax, self.spectrum_line, adjust_margins=False)
                apply_mpl_qss_style(self.spectrum_fig, self.resid_ax, None, adjust_margins=False)

                self.spectrum_ax.set_ylabel("Flux")
                self.resid_ax.axhline(0.0, color='#475569', lw=0.8, ls='--', zorder=1)
                self.resid_line, = self.resid_ax.step([], [], lw=0.8, color='#38bdf8', where='mid', zorder=3)
                self.resid_ax.set_ylabel("ΔF")
                self._apply_spectrum_layout()
                self.spectrum_canvas.mpl_connect('resize_event',
                                                 lambda _e: self._apply_spectrum_layout())

                # Mouse event connections
                self.spectrum_canvas.mpl_connect('button_press_event', self.on_mouse_press)
                self.spectrum_canvas.mpl_connect('motion_notify_event', self.on_mouse_drag)
                self.spectrum_canvas.mpl_connect('button_release_event', self.on_mouse_release)
                self.spectrum_canvas.mpl_connect("button_press_event", self.show_context_menu)
                self.spectrum_canvas.mpl_connect('motion_notify_event', self.on_spectrum_mouse_move)

                self.spectrum_canvas.setStyleSheet("background-color: #181b22; border: none;")

                self.spectrum_info_text = self.spectrum_ax.text(
                    0.01, 0.98, '',
                    transform=self.spectrum_ax.transAxes,
                    verticalalignment='top', horizontalalignment='left',
                    fontsize=ui_fs(8), color='#e2e8f0',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='#0f1218', alpha=0.72, edgecolor='#2b3242')
                )

                layout = self.right_panel.layout()
                layout.addWidget(self.spectrum_canvas, 1)

                # Thin horizontal pan scrollbar below the spectrum
                self.spec_hbar = QScrollBar(Qt.Horizontal)
                self.spec_hbar.setRange(0, 1000)
                self.spec_hbar.setValue(500)
                self.spec_hbar.setSingleStep(10)
                self.spec_hbar.setPageStep(100)
                self.spec_hbar.setFixedHeight(ui_px(8))
                self.spec_hbar.hide()
                self.spec_hbar.valueChanged.connect(self._spectrum_hbar_pan)
                layout.addWidget(self.spec_hbar)

            # Update raw spectrum step curve
            self.spectrum_line.set_xdata(wavelengths)
            self.spectrum_line.set_ydata(spectrum)

            # Update ±1σ measurement-error band around the raw spectrum
            if getattr(self, '_spec_err_band', None) is not None:
                try:
                    self._spec_err_band.remove()
                except Exception:
                    pass
                self._spec_err_band = None
            err = self._spaxel_error_spectrum()
            if err is not None:
                s_arr = np.asarray(spectrum, dtype=float)
                ok_e = np.isfinite(s_arr) & np.isfinite(err) & (err > 0)
                if np.any(ok_e):
                    lo_e = np.where(ok_e, s_arr - err, np.nan)
                    hi_e = np.where(ok_e, s_arr + err, np.nan)
                    self._spec_err_band = self.spectrum_ax.fill_between(
                        wavelengths, lo_e, hi_e,
                        color='#38bdf8', alpha=0.14, step='mid', linewidth=0, zorder=0.5)

            if not self.zoom_active:
                self.spectrum_ax.set_xlim(wavelengths.min(), wavelengths.max())
                self._spec_wav_min = float(wavelengths.min())
                self._spec_wav_max = float(wavelengths.max())
                self._spectrum_update_hbar()
                y_min, y_max = np.nanmin(spectrum), np.nanmax(spectrum)
            else:
                xlim_min, xlim_max = self.spectrum_ax.get_xlim()
                mask = (wavelengths >= xlim_min) & (wavelengths <= xlim_max)
                if np.any(mask):
                    y_min, y_max = np.nanmin(spectrum[mask]), np.nanmax(spectrum[mask])
                else:
                    y_min, y_max = np.nanmin(spectrum), np.nanmax(spectrum)

            padding = self.zoom_pad * (y_max - y_min)
            self.spectrum_ax.set_ylim(y_min - padding/2, y_max + padding)
            # Tick labels change width with the flux scale (0.5 vs -0.00125).
            # Re-fit the margins only when the scale class changes: measuring
            # costs ~15 ms, too much for every hover.
            _old = getattr(self, '_spec_layout_ylim', None)
            _new = self.spectrum_ax.get_ylim()
            if _old is not None and all(np.isfinite(_old)) and all(np.isfinite(_new)):
                _sa = max(abs(_old[0]), abs(_old[1])) or 1.0
                _sb = max(abs(_new[0]), abs(_new[1])) or 1.0
                if (not 0.2 < _sb / _sa < 5.0) or ((_old[0] < 0) != (_new[0] < 0)):
                    self._apply_spectrum_layout()

            self._update_residual_panel()
            self._refresh_spectrum_hud()
            # Deferred: on hover, update_buttons/rebuild_plot change this figure
            # again in the same event, and one coalesced render replaces three.
            self.spectrum_canvas.draw_idle()

    @staticmethod
    def _span_x_extent(span):
        """Return (x0, x1) of an axvspan.

        matplotlib >= 3.10 makes ``axvspan`` return a ``Rectangle`` (whose
        ``get_xy`` is a corner 2-tuple), while older versions returned a
        ``Polygon`` (whose ``get_xy`` is an Nx2 vertex array). Handle both.
        """
        if isinstance(span, patches.Rectangle):
            x = span.get_x()
            return x, x + span.get_width()
        xy = span.get_xy()
        return xy[:, 0].min(), xy[:, 0].max()

    @staticmethod
    def _span_set_x_extent(span, x0, x1):
        """Set the x-extent of an axvspan, for both Rectangle and Polygon."""
        if isinstance(span, patches.Rectangle):
            span.set_x(min(x0, x1))
            span.set_width(abs(x1 - x0))
            return
        xy = span.get_xy()
        n = len(xy)
        xy[:, 0] = [x0, x0, x1, x1, x0][:n]
        span.set_xy(xy)

    def _chanmap_draw_handles(self):
        """Draw (or refresh) ◀ / ▶ drag handles at the top edges of the channel map span."""
        for attr in ('_chanmap_handle_left', '_chanmap_handle_right'):
            h = getattr(self, attr, None)
            if h is not None:
                try: h.remove()
                except Exception: pass
            setattr(self, attr, None)

        if not self._chanmap_locked or self._chanmap_span is None:
            return
        if not hasattr(self, 'spectrum_ax') or self.spectrum_ax is None:
            return

        wav0, wav1 = self._span_x_extent(self._chanmap_span)
        xform = self.spectrum_ax.get_xaxis_transform()  # x: data coords, y: axes [0,1]

        kw = dict(transform=xform, va='top', fontsize=ui_fs(9),
                  color='#4fc3f7', fontweight='bold', clip_on=True,
                  zorder=10)
        self._chanmap_handle_left  = self.spectrum_ax.text(
            wav0, 0.97, '◀', ha='right', **kw)
        self._chanmap_handle_right = self.spectrum_ax.text(
            wav1, 0.97, '▶', ha='left',  **kw)

    def _chanmap_update_centre_display(self):
        """Update the centre-pixel button label from the current span limits."""
        global wavelengths
        if self._chanmap_span is None or wavelengths is None:
            self.chanmap_centre_btn.setText("Pixel: —")
            self.spec_bar_widget.hide()
            return
        wav0, wav1 = self._span_x_extent(self._chanmap_span)
        wav_centre = (wav0 + wav1) / 2
        pix = np.argmin(np.abs(wavelengths - wav_centre))
        self.chanmap_centre_btn.setText(f"Pixel: {pix}")
        self.spec_bar_widget.show()

    def _chanmap_shift(self, delta_pix):
        """Shift the locked channel map selection by delta_pix pixels."""
        global wavelengths
        if not self._chanmap_locked or self._chanmap_span is None or wavelengths is None:
            return
        wav0, wav1 = self._span_x_extent(self._chanmap_span)
        half_w = (wav1 - wav0) / 2
        wav_centre = (wav0 + wav1) / 2

        pix_centre = np.argmin(np.abs(wavelengths - wav_centre))
        new_pix = int(np.clip(pix_centre + delta_pix, 0, len(wavelengths) - 1))
        new_centre = wavelengths[new_pix]

        new_wav0 = new_centre - half_w
        new_wav1 = new_centre + half_w
        self._span_set_x_extent(self._chanmap_span, new_wav0, new_wav1)
        self._chanmap_draw_handles()
        self.spectrum_canvas.draw_idle()
        self._chanmap_update_centre_display()
        self._compute_channel_map(new_wav0, new_wav1)

    def _chanmap_centre_clicked(self):
        """Open a dialog to enter a new centre pixel — avoids keyboard focus stealing."""
        global wavelengths
        if not self._chanmap_locked or self._chanmap_span is None or wavelengths is None:
            return
        wav0, wav1 = self._span_x_extent(self._chanmap_span)
        current_pix = int(np.argmin(np.abs(wavelengths - (wav0 + wav1) / 2)))

        dialog = QDialog(self)
        dialog.setWindowTitle("Set centre pixel")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(f"Centre pixel (current: {current_pix})"))
        text_box = QLineEdit(str(current_pix))
        text_box.selectAll()
        layout.addWidget(text_box)
        btn_row = QHBoxLayout()
        ok_btn = QPushButton("OK")
        ok_btn.setDefault(True)
        cancel_btn = QPushButton("Cancel")
        btn_row.addWidget(ok_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

        def _apply():
            try:
                pix = int(np.clip(int(text_box.text()), 0, len(wavelengths) - 1))
            except ValueError:
                return
            half_w = (wav1 - wav0) / 2
            new_centre = wavelengths[pix]
            new_wav0 = new_centre - half_w
            new_wav1 = new_centre + half_w
            self._span_set_x_extent(self._chanmap_span, new_wav0, new_wav1)
            self._chanmap_draw_handles()
            self.spectrum_canvas.draw_idle()
            self._chanmap_update_centre_display()
            self._compute_channel_map(new_wav0, new_wav1)
            dialog.accept()

        ok_btn.clicked.connect(_apply)
        text_box.returnPressed.connect(_apply)
        cancel_btn.clicked.connect(dialog.reject)
        dialog.exec_()

    def keyReleaseEvent(self, event):
        """Release C/X/V to lock selections; C=line window, X/V=continuum windows."""
        # Handle subtraction window release (X or V)
        if event.key() in (Qt.Key_X, Qt.Key_V) and not event.isAutoRepeat():
            key_char = 'x' if event.key() == Qt.Key_X else 'v'
            sm = self._submap[key_char]
            if sm['active']:
                sm['active'] = False
                if self.spectrum_cursor_pos and sm['start'] is not None:
                    wav_end = self.spectrum_cursor_pos[0]
                    w0 = min(sm['start'], wav_end)
                    w1 = max(sm['start'], wav_end)
                    if abs(w1 - w0) < 1e-6:
                        # Tap = clear this window
                        if sm['span'] is not None:
                            try: sm['span'].remove()
                            except ValueError: pass
                        sm['span'] = None
                        sm['locked'] = False
                        self.spectrum_canvas.draw_idle()
                    else:
                        sm['locked'] = True
                self._compute_channel_map_with_subtraction()

        if event.key() == Qt.Key_C and self._chanmap_active and not event.isAutoRepeat():
            self._chanmap_active = False
            if self.spectrum_cursor_pos and self._chanmap_start is not None:
                wav_end = self.spectrum_cursor_pos[0]
                wav0 = min(self._chanmap_start, wav_end)
                wav1 = max(self._chanmap_start, wav_end)
                if abs(wav1 - wav0) < 1e-6:
                    # Zero-width tap: clear selection and restore white-light
                    if self._chanmap_span is not None:
                        try: self._chanmap_span.remove()
                        except ValueError: pass
                        self._chanmap_span = None
                    self._chanmap_locked = False
                    self._chanmap_draw_handles()  # removes handles
                    # Also clear all subtraction windows
                    for _sm in self._submap.values():
                        if _sm['span'] is not None:
                            try: _sm['span'].remove()
                            except ValueError: pass
                        _sm.update({'span': None, 'locked': False, 'active': False, 'start': None})
                    self.chanmap_centre_btn.setText("Pixel: —")
                    self.spec_bar_widget.hide()
                    self.spectrum_canvas.draw_idle()
                    self.draw_image(FITS_DATA, self._last_cmap, self._last_scale, from_fits=True)
                else:
                    self._chanmap_locked = True
                    self._compute_channel_map(wav0, wav1)
                    self._chanmap_update_centre_display()
                    self._chanmap_draw_handles()
                    self.spectrum_canvas.draw_idle()

    def _compute_channel_map(self, wav0, wav1):
        """Store the current line window limits and trigger the full (subtracted) map."""
        self._chanmap_wav0 = wav0
        self._chanmap_wav1 = wav1
        self._compute_channel_map_with_subtraction()

    def _compute_channel_map_with_subtraction(self):
        """Compute the (optionally continuum-subtracted) channel map and display it.

        Line map  = sum of flux within the C window [wav0, wav1] per spaxel.
        Continuum = mean flux per channel, averaged across any locked X/V windows,
                    then scaled to the number of channels in the C window.
        Result    = Line map − Continuum  (if at least one subtraction window exists)
                  = Line map              (if no subtraction windows are locked)
        """
        global wavelengths
        if self.fits_data is None or wavelengths is None:
            return
        if not hasattr(self, '_chanmap_wav0'):
            return

        wav0, wav1 = self._chanmap_wav0, self._chanmap_wav1
        line_mask = (wavelengths >= wav0) & (wavelengths <= wav1)
        if not np.any(line_mask):
            return

        n_line = line_mask.sum()
        line_map = np.nansum(self.fits_data[line_mask, :, :], axis=0)

        # Gather locked subtraction windows
        cont_estimates = []
        for key_char, sm in self._submap.items():
            if sm['locked'] and sm['span'] is not None:
                sw0, sw1 = self._span_x_extent(sm['span'])
                cont_mask = (wavelengths >= sw0) & (wavelengths <= sw1)
                n_cont = cont_mask.sum()
                if n_cont > 0:
                    # Mean flux per channel in this window → scale to line width
                    mean_per_chan = np.nansum(self.fits_data[cont_mask, :, :], axis=0) / n_cont
                    cont_estimates.append(mean_per_chan)

        cmap  = getattr(self, '_last_cmap',  'gray')
        scale = getattr(self, '_last_scale', 'linear')

        if cont_estimates:
            # Average the sideband estimates then scale to line window width
            cont_map = np.mean(cont_estimates, axis=0) * n_line
            result = line_map - cont_map
            print(f"Continuum-subtracted map: {n_line} line ch, "
                  f"{len(cont_estimates)} sideband(s)")
        else:
            result = line_map
            print(f"Channel map: {n_line} channels [{wav0:.2f} – {wav1:.2f}]")

        _d = max(1, wave_decimals() - 1)
        self._cbar_label = f'Channel [{wav0:.{_d}f}–{wav1:.{_d}f} {wave_label()}]'
        self.draw_image(result, cmap, scale)

    def _toggle_spaxel_lock(self):
        """Toggle spaxel lock (L key or Cube HUD button) and sync per-spaxel model."""
        self.locked = not self.locked
        print(f"Lock {'enabled' if self.locked else 'disabled'}")
        if hasattr(self, 'red_rect'):
            self.red_rect.set_edgecolor('#ef4444' if self.locked else '#f59e0b')
            self.canvas.draw_idle()
        if self.locked and self.current_spaxel is not None:
            self._load_spaxel_model(int(self.current_spaxel[0]),
                                    int(self.current_spaxel[1]))
        elif not self.locked and self._edit_spaxel is None:
            self._reset_to_base_model()
        self._refresh_spectrum_hud()

    def keyPressEvent(self, event):
        key = event.text().lower()

        global df_cont, df
        if event.key() == Qt.Key_L:
            self._toggle_spaxel_lock()

        if event.key() == Qt.Key_F:
            print(df)
            # for line in self.spectrum_ax.get_lines():
            #     print(line)
                
            # self.active_line.remove()
            # self.spectrum_canvas.draw_idle()  # Efficient redrawing
            
            
        if event.key() == Qt.Key_D and not event.isAutoRepeat():
            # Start or finish drawing a line in the spectrum plot
            if not self.drawing_line:
                # Start drawing a line: store the first point (cursor position)
                self.line_start = self.spectrum_cursor_pos
                self.drawing_line = True
                self._set_spectrum_hint(
                    'Linear continuum   •   D: set end point    (drag to position)')

                # Create a new line object in the spectrum plot (only x-coordinates for the start)
                start_x, start_y = self.line_start
                self.current_line, = self.spectrum_ax.plot([start_x, start_x], [start_y, start_y], color='lime', lw=1)
                self.spectrum_canvas.draw()  # Refresh the canvas with the new line
            else:
                # Finish the line at the current cursor position
                self.finalize_line()
                self.drawing_line = False
                self._clear_spectrum_hint()
                # print(f"Line finalized from {self.line_start} to {self.spectrum_cursor_pos}")
                self.slope = (self.spectrum_cursor_pos[1]-self.line_start[1])/(self.spectrum_cursor_pos[0]-self.line_start[0])
                self.intercept = self.line_start[1] - self.slope * self.line_start[0]

                if self._edit_spaxel is not None:
                    # Edit mode: REPLACE the start-x region's continuum in place
                    rid = self._region_id_at(self.line_start[0])
                    if rid is None:
                        self._set_spectrum_hint('Draw start was not inside an existing region.')
                    else:
                        self._replace_region_continuum(rid, 'linear',
                                                       slope=self.slope, intercept=self.intercept)
                        self._mark_init_guess_spaxel()
                        self._persist_edit_override()
                        self._redraw_edit_model()
                else:
                    data_cont = {'Continuum Name': ['Continuum'],
                                 'x1': [round(self.line_start[0],2)],
                                 'x2': [round(self.spectrum_cursor_pos[0],2)],
                                 'Slope_0': [self.slope],
                                 'Intercept_0': [self.intercept],
                                 'Slope_fit': [np.nan],
                                 'Intercept_fit': [np.nan],
                                 'region_ID': [len(df_cont)],
                                 'lineactor': [self.current_line],
                                 'cont_type': ['linear'],
                                 'knots_x': [[]],
                                 'knots_y_0': [[]],
                                 'knots_y_fit': [[]],
                                 'poly_degree': [np.nan],
                                 'poly_coef_0': [[]],
                                 'poly_coef_fit': [[]]}
                    df_cont_new = pd.DataFrame(data_cont)
                    if len(df_cont) == 0:
                        df_cont = df_cont_new
                    else:
                        df_cont = pd.concat([df_cont, df_cont_new], ignore_index=True)

                    # Ensure the Fit Parameters dock is open, then add the new spectral region frame
                    self._ensure_fit_params_open_and_add_region()
                    # Mark this spaxel with a blue square immediately on continuum placement
                    if self.current_spaxel is not None:
                        self._init_guess_spaxel = (int(self.current_spaxel[0]), int(self.current_spaxel[1]))
                        if self._blue_rect is not None:
                            self._place_spaxel_box(self._blue_rect, *self._init_guess_spaxel)
                            self._blue_rect.set_visible(True)
                            self.canvas.draw_idle()

        if event.key() == Qt.Key_C and not event.isAutoRepeat():
            # Always start a fresh selection immediately on press.
            # If a previous locked box exists, discard it without a separate clear step.
            if not hasattr(self, 'spectrum_cursor_pos') or not self.spectrum_cursor_pos:
                pass  # cursor not over spectrum — do nothing
            else:
                wav = self.spectrum_cursor_pos[0]
                if wav is not None:
                    # Clear any existing span
                    if self._chanmap_span is not None:
                        try: self._chanmap_span.remove()
                        except ValueError: pass
                        self._chanmap_span = None
                    # Start new selection immediately at current cursor wavelength
                    self._chanmap_active = True
                    self._chanmap_locked = False
                    self._chanmap_start  = wav
                    self._chanmap_span = self.spectrum_ax.axvspan(
                        wav, wav,
                        alpha=0.25, color='#4fc3f7', zorder=0
                    )
                    self.spectrum_canvas.draw_idle()

        # X and V keys: subtraction windows (only when channel map is locked)
        if event.key() in (Qt.Key_X, Qt.Key_V) and not event.isAutoRepeat():
            if not self._chanmap_locked:
                pass  # No channel window yet — ignore
            elif hasattr(self, 'spectrum_cursor_pos') and self.spectrum_cursor_pos:
                wav = self.spectrum_cursor_pos[0]
                key_char = 'x' if event.key() == Qt.Key_X else 'v'
                sm = self._submap[key_char]
                # Clear existing span for this key
                if sm['span'] is not None:
                    try: sm['span'].remove()
                    except ValueError: pass
                    sm['span'] = None
                sm['active'] = True
                sm['locked'] = False
                sm['start']  = wav
                sm['span'] = self.spectrum_ax.axvspan(
                    wav, wav, alpha=0.20, color='#ef5350', zorder=0
                )
                self.spectrum_canvas.draw_idle()

        if event.key() == Qt.Key_G and not event.isAutoRepeat():
            if not self.gaussian_active:
                # First press of 'g': Start Gaussian fitting
                x_cursor, y_cursor = self.spectrum_cursor_pos  # Get cursor position
                self.line_region = self.get_line_region(x_cursor)  # Check if cursor is in x1, x2 range
                if self.line_region is not None:
                    # self.gaussian_active = True
                    self.initial_x = x_cursor  # Lock centroid position
                    self.current_sigma = 10
                    self.current_amplitude = y_cursor
                    
                    # Plot initial Gaussian
                    self.start_gaussian_adjustment(self.line_region['region_ID'])
                    if self.gaussian_active:
                        self._set_spectrum_hint(
                            'Gaussian line   •   move cursor to set width/height    '
                            'G: lock')
                    # self.draw_gaussian(line_region, self.initial_x, self.current_sigma, self.current_amplitude)
            else:
                # Second press of 'g': Lock the Gaussian
                self.gaussian_active = False
                self.save_gaussian(self.line_region['region_ID'])
                self._clear_spectrum_hint()

        # ── Spline continuum drawing (connect-the-dots) ──────────────────────
        # S = add a knot at the cursor; Enter = finalize; Backspace = undo last
        # knot; Esc = cancel. A live segment follows the cursor while drawing.
        if event.key() == Qt.Key_S and not event.isAutoRepeat():
            if (getattr(self, 'spectrum_ax', None) is not None
                    and self.spectrum_cursor_pos
                    and self.spectrum_cursor_pos[0] is not None):
                self._spline_add_knot(*self.spectrum_cursor_pos)
        if self._spline_drawing and not event.isAutoRepeat():
            if event.key() in (Qt.Key_Return, Qt.Key_Enter):
                self._spline_finalize()
            elif event.key() == Qt.Key_Backspace:
                self._spline_undo_knot()
            elif event.key() == Qt.Key_Escape:
                self._spline_cancel()

        # ── Polynomial continuum drawing (two-click range) ───────────────────
        # 1st P = range start; 2nd P = range end → fit a Chebyshev polynomial to
        # the spectrum in that range. Esc cancels.
        if event.key() == Qt.Key_P and not event.isAutoRepeat():
            if (getattr(self, 'spectrum_ax', None) is not None
                    and self.spectrum_cursor_pos
                    and self.spectrum_cursor_pos[0] is not None):
                self._poly_click(self.spectrum_cursor_pos[0])
        if self._poly_drawing and event.key() == Qt.Key_Escape and not event.isAutoRepeat():
            self._poly_cancel()

    # ── Spline continuum helpers ─────────────────────────────────────────────

    @staticmethod
    def _eval_spline(knots_x, knots_y, x):
        """Evaluate a continuum spline defined by (knots_x, knots_y) at x.

        Uses an interpolating B-spline of order k = min(3, n_knots-1): 2 knots
        → linear, 3 → quadratic, >=4 → cubic. Values outside the knot span are
        clamped to the nearest end knot.
        """
        kx = np.asarray(knots_x, dtype=float)
        ky = np.asarray(knots_y, dtype=float)
        order = np.argsort(kx)
        kx, ky = kx[order], ky[order]
        # Drop duplicate x (spline requires strictly increasing x)
        keep = np.concatenate(([True], np.diff(kx) > 0))
        kx, ky = kx[keep], ky[keep]
        x = np.asarray(x, dtype=float)
        if kx.size < 2:
            return np.full_like(x, ky[0] if ky.size else 0.0)
        k = min(3, kx.size - 1)
        from scipy.interpolate import make_interp_spline
        spl = make_interp_spline(kx, ky, k=k)
        xc = np.clip(x, kx[0], kx[-1])   # clamp outside knot span
        return spl(xc)

    @staticmethod
    def _eval_poly(coefs, x1, x2, x):
        """Evaluate a Chebyshev-basis continuum polynomial over domain [x1, x2].

        coefs are the Chebyshev coefficients (length degree+1). Uses
        numpy.polynomial.Chebyshev so the domain mapping [x1,x2]→[-1,1] (which
        keeps the fit well-conditioned at spectral wavelengths) is handled
        automatically. Mirrors HyperCube_ModelFunctions.eval_poly.
        """
        c = np.asarray(coefs, dtype=float)
        x = np.asarray(x, dtype=float)
        if c.size == 0:
            return np.zeros_like(x)
        if not (np.isfinite(x1) and np.isfinite(x2) and x2 > x1):
            return np.full_like(x, c[0])
        return np.polynomial.Chebyshev(c, domain=[float(x1), float(x2)])(x)

    def _spline_redraw_preview(self):
        """Redraw the knot markers, the connect-the-dots spline preview, and the
        live rubber-band segment to the cursor during drawing."""
        ax = self.spectrum_ax
        if ax is None:
            return
        # Clear old preview artists
        for attr in ('_spline_dot_artist', '_spline_poly_artist', '_spline_rubber_artist'):
            a = getattr(self, attr, None)
            if a is not None:
                try: a.remove()
                except Exception: pass
                setattr(self, attr, None)
        if not self._spline_knots:
            self.spectrum_canvas.draw_idle()
            return
        kx = [p[0] for p in self._spline_knots]
        ky = [p[1] for p in self._spline_knots]
        # Knot markers
        self._spline_dot_artist, = ax.plot(kx, ky, 'o', color='#ffd54f',
                                           ms=6, zorder=6)
        # Spline preview through the knots (or single point)
        if len(self._spline_knots) >= 2:
            xs = np.linspace(min(kx), max(kx), 300)
            ys = self._eval_spline(kx, ky, xs)
            self._spline_poly_artist, = ax.plot(xs, ys, color='lime', lw=1.2, zorder=5)
        # Rubber-band from last knot to current cursor
        if self.spectrum_cursor_pos and self.spectrum_cursor_pos[0] is not None:
            cx, cy = self.spectrum_cursor_pos
            self._spline_rubber_artist, = ax.plot([kx[-1], cx], [ky[-1], cy],
                                                  color='lime', lw=0.8,
                                                  linestyle='--', zorder=5)
        self.spectrum_canvas.draw_idle()

    def _spline_add_knot(self, x, y):
        """Add a knot at (x, y) and refresh the preview."""
        self._spline_drawing = True
        self._spline_knots.append((float(x), float(y)))
        self._set_spectrum_hint(
            'Spline continuum   •   S: add knot    Enter: submit    '
            'Backspace: undo    Esc: cancel')
        self._spline_redraw_preview()

    def _spline_undo_knot(self):
        """Remove the most recently placed knot."""
        if self._spline_knots:
            self._spline_knots.pop()
        if not self._spline_knots:
            self._spline_drawing = False
            self._clear_spectrum_hint()
        self._spline_redraw_preview()

    def _spline_cancel(self):
        """Discard the in-progress spline."""
        self._spline_knots = []
        self._spline_drawing = False
        self._clear_spectrum_hint()
        self._spline_redraw_preview()

    def _spline_clear_preview_artists(self):
        for attr in ('_spline_dot_artist', '_spline_poly_artist', '_spline_rubber_artist'):
            a = getattr(self, attr, None)
            if a is not None:
                try: a.remove()
                except Exception: pass
                setattr(self, attr, None)

    def _set_spectrum_hint(self, text):
        """Show a small instructional banner at the top of the spectrum axes
        (used during interactive spline/polynomial drawing)."""
        ax = getattr(self, 'spectrum_ax', None)
        if ax is None:
            return
        self._clear_spectrum_hint()
        self._spectrum_hint_artist = ax.text(
            0.5, 0.98, text, transform=ax.transAxes, ha='center', va='top',
            fontsize=ui_fs(9), color='#ffd54f', zorder=10,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='black',
                      alpha=0.65, edgecolor='#ffd54f'))
        if getattr(self, 'spectrum_canvas', None) is not None:
            self.spectrum_canvas.draw_idle()

    def _clear_spectrum_hint(self):
        a = getattr(self, '_spectrum_hint_artist', None)
        if a is not None:
            try: a.remove()
            except Exception: pass
            self._spectrum_hint_artist = None
        if getattr(self, 'spectrum_canvas', None) is not None:
            self.spectrum_canvas.draw_idle()

    def _redraw_spline_region(self, region_id):
        """Redraw a committed spline region's continuum line from its current
        knots_x / knots_y_0 (used after editing knots in the panel)."""
        global df_cont
        if getattr(self, 'spectrum_ax', None) is None:
            return
        row = df_cont.loc[df_cont['region_ID'] == region_id]
        if len(row) == 0:
            return
        kx = _as_float_list(row['knots_x'].item())
        ky = _as_float_list(row['knots_y_0'].item())
        if len(kx) < 2:
            return
        xs = np.linspace(min(kx), max(kx), 400)
        ys = self._eval_spline(kx, ky, xs)
        la = row['lineactor'].item()
        if isinstance(la, plt.Line2D):
            la.set_data(xs, ys)
        else:
            new_line, = self.spectrum_ax.plot(xs, ys, color='lime', lw=1, zorder=4)
            df_cont.loc[df_cont['region_ID'] == region_id, 'lineactor'] = new_line
        self.spectrum_canvas.draw_idle()

    def _redraw_poly_region(self, region_id):
        """Redraw a polynomial region's continuum line from its current degree /
        poly_coef_0 (used after editing the degree in the panel)."""
        global df_cont
        if getattr(self, 'spectrum_ax', None) is None:
            return
        row = df_cont.loc[df_cont['region_ID'] == region_id]
        if len(row) == 0:
            return
        x1 = float(row['x1'].item()); x2 = float(row['x2'].item())
        coefs = _as_float_list(row['poly_coef_0'].item())
        if len(coefs) < 1 or not (x2 > x1):
            return
        xs = np.linspace(x1, x2, 400)
        ys = self._eval_poly(coefs, x1, x2, xs)
        la = row['lineactor'].item()
        if isinstance(la, plt.Line2D):
            la.set_data(xs, ys)
        else:
            new_line, = self.spectrum_ax.plot(xs, ys, color='lime', lw=1, zorder=4)
            df_cont.loc[df_cont['region_ID'] == region_id, 'lineactor'] = new_line
        self.spectrum_canvas.draw_idle()

    def _spline_finalize(self):
        """Commit the placed knots as a spline continuum region in df_cont."""
        global df_cont
        if len(self._spline_knots) < 2:
            print("Spline needs at least 2 knots to finalize.")
            return
        # Sort knots by x and split into arrays
        knots = sorted(self._spline_knots, key=lambda p: p[0])
        kx = [round(float(p[0]), 4) for p in knots]
        ky = [float(p[1]) for p in knots]

        # Remove the transient preview artists, then draw the committed spline
        # as this region's continuum 'lineactor' so the existing plot/refresh
        # machinery can manage it.
        self._spline_clear_preview_artists()

        if self._edit_spaxel is not None:
            # Edit mode: REPLACE the region containing the knots, in place.
            rid = self._region_id_at(kx[0])
            if rid is None:
                rid = self._region_id_at(0.5 * (kx[0] + kx[-1]))
            self._spline_knots = []
            self._spline_drawing = False
            self._clear_spectrum_hint()
            if rid is None:
                self._set_spectrum_hint('Spline knots were not inside an existing region.')
                self.spectrum_canvas.draw_idle()
                return
            self._replace_region_continuum(rid, 'spline', knots_x=kx, knots_y=ky)
            self._mark_init_guess_spaxel()
            self._persist_edit_override()
            self._redraw_edit_model()
            return

        xs = np.linspace(kx[0], kx[-1], 400)
        ys = self._eval_spline(kx, ky, xs)
        spline_line, = self.spectrum_ax.plot(xs, ys, color='lime', lw=1, zorder=4)

        region_id = len(df_cont)
        data_cont = {'Continuum Name': ['Spline'],
                     'x1': [kx[0]],
                     'x2': [kx[-1]],
                     'Slope_0': [np.nan],
                     'Intercept_0': [np.nan],
                     'Slope_fit': [np.nan],
                     'Intercept_fit': [np.nan],
                     'region_ID': [region_id],
                     'lineactor': [spline_line],
                     'cont_type': ['spline'],
                     'knots_x': [kx],
                     'knots_y_0': [ky],
                     'knots_y_fit': [[]],
                     'poly_degree': [np.nan],
                     'poly_coef_0': [[]],
                     'poly_coef_fit': [[]]}
        df_cont_new = pd.DataFrame(data_cont)
        if len(df_cont) == 0:
            df_cont = df_cont_new
        else:
            df_cont = pd.concat([df_cont, df_cont_new], ignore_index=True)

        # Reset drawing state
        self._spline_knots = []
        self._spline_drawing = False
        self._clear_spectrum_hint()
        self.spectrum_canvas.draw_idle()

        # Open / add the region panel and mark the init-guess spaxel (mirrors D).
        self._ensure_fit_params_open_and_add_region()
        if self.current_spaxel is not None:
            self._init_guess_spaxel = (int(self.current_spaxel[0]), int(self.current_spaxel[1]))
            if self._blue_rect is not None:
                self._place_spaxel_box(self._blue_rect, *self._init_guess_spaxel)
                self._blue_rect.set_visible(True)
                self.canvas.draw_idle()

    # ── Polynomial continuum helpers ─────────────────────────────────────────

    def _load_spaxel_model(self, x, y):
        """Load spaxel (x,y)'s per-spaxel model into the active df_cont / df and
        rebuild the fit-params panel so the continuum type/values and line
        initial guesses reflect THIS spaxel.  Unedited spaxels fall back to the
        base template (so the panel 'snaps back' to the base continuum type)."""
        global df_cont, df, base_df_cont, base_df, spaxel_overrides
        if base_df_cont is None:
            return  # no template captured yet (model still being built / no fit)
        key = (int(x), int(y))
        if key in spaxel_overrides:
            df_cont = spaxel_overrides[key]['df_cont']
            df = spaxel_overrides[key]['df']
        else:
            df_cont = base_df_cont.copy(deep=True)
            df = base_df.copy(deep=True)
        # Artist references don't survive being shared across panel rebuilds;
        # null them so rebuild_plot creates fresh curves for this spaxel.
        if 'lineactor' in df_cont.columns:
            df_cont['lineactor'] = None
        if 'curveactor' in df.columns:
            df['curveactor'] = None
        if self.fit_params_window is not None:
            self.fit_params_window.rebuild_fit_panel(show_fit=True, x=int(x), y=int(y))

    def _reset_to_base_model(self):
        """Set the active df_cont/df back to the base template and rebuild the
        panel — used on unlock so the panel doesn't keep showing the last-locked
        spaxel's per-spaxel continuum type."""
        global df_cont, df, base_df_cont, base_df
        if base_df_cont is None:
            return
        df_cont = base_df_cont.copy(deep=True)
        df = base_df.copy(deep=True)
        if 'lineactor' in df_cont.columns:
            df_cont['lineactor'] = None
        if 'curveactor' in df.columns:
            df['curveactor'] = None
        if self.fit_params_window is not None:
            cx = cy = None
            if self.current_spaxel is not None:
                cx, cy = int(self.current_spaxel[0]), int(self.current_spaxel[1])
            self.fit_params_window.rebuild_fit_panel(show_fit=True, x=cx, y=cy)

    def _draw_edited_overlay(self):
        """Redraw the translucent blue boxes over edited spaxels (the keys of
        spaxel_overrides) when the overlay is toggled on."""
        global spaxel_overrides
        for p in getattr(self, '_edited_overlay_patches', []):
            try: p.remove()
            except Exception: pass
        self._edited_overlay_patches = []
        if getattr(self, '_edited_overlay_on', False) and getattr(self, 'ax', None) is not None:
            for (x, y) in spaxel_overrides.keys():
                xd, yd = self._cube_display_xy(x, y)
                rect = patches.Rectangle((xd - 0.5, yd - 0.5), 1, 1,
                                         linewidth=1.0, edgecolor='#4fc3f7',
                                         facecolor='#4fc3f7', alpha=0.30, zorder=6)
                self.ax.add_patch(rect)
                self._edited_overlay_patches.append(rect)
        if getattr(self, 'canvas', None) is not None:
            self.canvas.draw_idle()

    def toggle_edited_overlay(self):
        """Toggle the translucent-box overlay marking edited spaxels."""
        self._edited_overlay_on = not getattr(self, '_edited_overlay_on', False)
        self._draw_edited_overlay()

    def _draw_prior_overlay(self, redraw=True):
        """Green shading on spaxels where the CiK prior acted (`cik_applied`), with
        opacity ∝ λ_eff/λ: full where the context was familiar, fainter where the
        out-of-distribution taper weakened it. Skipped spaxels stay clear. One RGBA
        image layer rather than a Rectangle per spaxel (real fits mark ~10⁴ spaxels)."""
        global df_fit
        if getattr(self, '_prior_overlay_artist', None) is not None:
            try: self._prior_overlay_artist.remove()
            except Exception: pass
        self._prior_overlay_artist = None
        ax = getattr(self, 'ax', None)
        if (getattr(self, '_prior_overlay_on', False) and ax is not None
                and isinstance(df_fit, pd.DataFrame) and 'cik_applied' in df_fit.columns
                and FITS_DATA is not None):
            ny, nx = int(FITS_DATA.shape[-2]), int(FITS_DATA.shape[-1])
            rgba = np.zeros((ny, nx, 4))
            rgba[..., 1] = 0.85                      # green
            on = df_fit[df_fit['cik_applied'] == True]
            if len(on):
                xs = pd.to_numeric(on['spaxel_x'], errors='coerce').astype(int).to_numpy()
                ys = pd.to_numeric(on['spaxel_y'], errors='coerce').astype(int).to_numpy()
                lam = pd.to_numeric(on.get('cik_lambda'), errors='coerce').to_numpy(float)
                req = (pd.to_numeric(on['cik_lambda_requested'], errors='coerce').to_numpy(float)
                       if 'cik_lambda_requested' in on.columns else lam)
                frac = np.clip(np.divide(lam, req, out=np.ones_like(lam), where=req > 0), 0, 1)
                ok = (xs >= 0) & (xs < nx) & (ys >= 0) & (ys < ny)
                rgba[ys[ok], xs[ok], 3] = 0.15 + 0.25*np.nan_to_num(frac[ok], nan=1.0)
                xl, yl = ax.get_xlim(), ax.get_ylim()
                rgba = self._cube_view_2d(rgba)
                vy, vx = rgba.shape[:2]
                self._prior_overlay_artist = ax.imshow(
                    rgba, origin='lower', extent=(-0.5, vx - 0.5, -0.5, vy - 0.5),
                    interpolation='nearest', zorder=6, aspect=ax.get_aspect())
                ax.set_xlim(xl); ax.set_ylim(yl)
        if redraw and getattr(self, 'canvas', None) is not None:
            self.canvas.draw_idle()

    def toggle_prior_overlay(self):
        """Toggle the green overlay marking spaxels fitted with the CiK prior."""
        global df_fit
        self._prior_overlay_on = not getattr(self, '_prior_overlay_on', False)
        if (self._prior_overlay_on and (not isinstance(df_fit, pd.DataFrame)
                                        or 'cik_applied' not in df_fit.columns)):
            print('Prior-on overlay: no CiK-prior fit loaded (no cik_applied column).')
        self._draw_prior_overlay()

    # ── Stage B: graphical in-place editing in single-spaxel edit mode ────────

    def _region_id_at(self, x):
        """region_ID of the region whose [x1,x2] contains x, else None."""
        row = self.get_line_region(x)
        if row is None:
            return None
        return int(np.int64(row['region_ID']))

    def _replace_region_continuum(self, region_id, cont_type, slope=np.nan, intercept=np.nan,
                                  knots_x=None, knots_y=None, poly_coef=None, poly_degree=np.nan):
        """Replace one region's continuum (type + shape) in place, preserving its
        x-range, region_ID and lines. Used by edit-mode d/s/p so the locked
        schema (region/line count) is never changed."""
        global df_cont
        # Ensure all continuum-type columns exist (regions made via '+ Region'
        # may lack the spline/poly columns).
        for col in ('cont_type', 'knots_x', 'knots_y_0', 'knots_y_fit',
                    'poly_degree', 'poly_coef_0', 'poly_coef_fit'):
            if col not in df_cont.columns:
                if col in ('poly_degree',):
                    df_cont[col] = np.nan
                elif col == 'cont_type':
                    df_cont[col] = 'linear'
                else:
                    df_cont[col] = [[] for _ in range(len(df_cont))]
        m = np.int64(df_cont['region_ID']) == np.int64(region_id)
        if not m.any():
            return
        idx = df_cont.index[m][0]
        # Reset type-specific columns, then set the chosen type's params.
        df_cont.at[idx, 'cont_type']    = cont_type
        df_cont.at[idx, 'lineactor']    = None
        df_cont.at[idx, 'Slope_0']      = np.nan
        df_cont.at[idx, 'Intercept_0']  = np.nan
        df_cont.at[idx, 'knots_x']      = []
        df_cont.at[idx, 'knots_y_0']    = []
        df_cont.at[idx, 'knots_y_fit']  = []
        df_cont.at[idx, 'poly_degree']  = np.nan
        df_cont.at[idx, 'poly_coef_0']  = []
        df_cont.at[idx, 'poly_coef_fit'] = []
        if cont_type == 'linear':
            df_cont.at[idx, 'Slope_0']        = slope
            df_cont.at[idx, 'Intercept_0']    = intercept
            df_cont.at[idx, 'Continuum Name'] = 'Continuum'
        elif cont_type == 'spline':
            df_cont.at[idx, 'knots_x']        = list(knots_x or [])
            df_cont.at[idx, 'knots_y_0']      = list(knots_y or [])
            df_cont.at[idx, 'Continuum Name'] = 'Spline'
        elif cont_type == 'poly':
            df_cont.at[idx, 'poly_coef_0']    = list(poly_coef or [])
            df_cont.at[idx, 'poly_degree']    = poly_degree
            df_cont.at[idx, 'Continuum Name'] = 'Polynomial'

    def _persist_edit_override(self):
        """Snapshot the active model into this spaxel's override entry."""
        global spaxel_overrides, df_cont, df
        if self._edit_spaxel is None:
            return
        ov_cont = df_cont.copy(deep=True)
        ov_df   = df.copy(deep=True)
        if 'lineactor' in ov_cont.columns:
            ov_cont['lineactor'] = None
        if 'curveactor' in ov_df.columns:
            ov_df['curveactor'] = None
        spaxel_overrides[self._edit_spaxel] = {'df_cont': ov_cont, 'df': ov_df}

    def _redraw_edit_model(self):
        """Clear model curves, draw the override's init-guess model for every
        region, and rebuild the panel (continuum type may have changed)."""
        global df_cont
        for ln in self.spectrum_ax.lines[:]:
            if ln.get_label() != '_child0':
                try: ln.remove()
                except ValueError: pass
        self.gaussian_component_lines.clear()
        if 'lineactor' in df_cont.columns:
            df_cont['lineactor'] = None
        ex, ey = self._edit_spaxel if self._edit_spaxel else (0, 0)
        for rid in np.unique(np.int64(df_cont['region_ID'])):
            self.rebuild_plot(rid, from_file=True, show_init=True, show_fit=False, x=ex, y=ey)
        self.spectrum_canvas.draw_idle()
        if self.fit_params_window is not None:
            self.fit_params_window.rebuild_fit_panel(show_fit=False, x=ex, y=ey)

    def _mark_init_guess_spaxel(self):
        """Mark the current spaxel as the init-guess spaxel (blue square)."""
        if self.current_spaxel is not None:
            self._init_guess_spaxel = (int(self.current_spaxel[0]), int(self.current_spaxel[1]))
            if self._blue_rect is not None:
                self._place_spaxel_box(self._blue_rect, *self._init_guess_spaxel)
                self._blue_rect.set_visible(True)
                self.canvas.draw_idle()

    def _poly_clear_preview_artists(self):
        a = getattr(self, '_poly_preview_artist', None)
        if a is not None:
            try: a.remove()
            except Exception: pass
            self._poly_preview_artist = None
        for e in getattr(self, '_poly_edge_artists', []) or []:
            try: e.remove()
            except Exception: pass
        self._poly_edge_artists = []

    def _poly_redraw_preview(self):
        """Live preview during 'P' selection: thin markers at the range edges
        plus the polynomial that would be fit to the data in the range so far."""
        ax = self.spectrum_ax
        if ax is None or self._poly_x1 is None:
            return
        self._poly_clear_preview_artists()
        cur = self.spectrum_cursor_pos[0] if (self.spectrum_cursor_pos and
                                              self.spectrum_cursor_pos[0] is not None) else self._poly_x1
        x1, x2 = sorted([self._poly_x1, cur])
        # Range-edge markers
        for xe in (x1, x2):
            self._poly_edge_artists.append(
                ax.axvline(xe, color='#ffb74d', lw=0.8, ls='--', zorder=5))
        # Fitted-polynomial preview curve
        if getattr(self, 'spectrum_line', None) is not None and x2 > x1:
            xx = np.asarray(self.spectrum_line.get_xdata(), dtype=float)
            yy = np.asarray(self.spectrum_line.get_ydata(), dtype=float)
            m = (xx >= x1) & (xx <= x2) & np.isfinite(yy)
            n = int(np.count_nonzero(m))
            if n >= 2:
                deg = int(max(1, min(self._poly_default_degree, n - 1)))
                try:
                    cheb = np.polynomial.Chebyshev.fit(xx[m], yy[m], deg, domain=[x1, x2])
                    xs = np.linspace(x1, x2, 300)
                    self._poly_preview_artist, = ax.plot(xs, cheb(xs),
                                                         color='lime', lw=1.2, zorder=6)
                except Exception:
                    pass
        self.spectrum_canvas.draw_idle()

    def _poly_click(self, x):
        """Handle a 'P' press: first sets the range start, second finalizes."""
        if not self._poly_drawing:
            self._poly_drawing = True
            self._poly_x1 = float(x)
            self._set_spectrum_hint(
                'Polynomial continuum   •   P: set range end (fit to data)    '
                'Esc: cancel')
            self._poly_redraw_preview()
        else:
            self._poly_finalize(float(x))

    def _poly_cancel(self):
        """Abort an in-progress polynomial range selection."""
        self._poly_clear_preview_artists()
        self._poly_drawing = False
        self._poly_x1 = None
        self._clear_spectrum_hint()
        self.spectrum_canvas.draw_idle()

    def _poly_finalize(self, x2):
        """Commit the [x1, x2] range as a Chebyshev-polynomial continuum region,
        seeded by a least-squares fit to the displayed spectrum in that range."""
        global df_cont
        x1, x2 = sorted([self._poly_x1, float(x2)])
        # Clear the preview curve + edge markers
        self._poly_clear_preview_artists()
        self._poly_drawing = False
        self._poly_x1 = None
        self._clear_spectrum_hint()

        if not np.isfinite(x1) or not np.isfinite(x2) or (x2 - x1) <= 0:
            self.spectrum_canvas.draw_idle()
            return

        # Sample the displayed spectrum inside the range for the initial LSQ fit.
        if getattr(self, 'spectrum_line', None) is None:
            return
        xx = np.asarray(self.spectrum_line.get_xdata(), dtype=float)
        yy = np.asarray(self.spectrum_line.get_ydata(), dtype=float)

        if self._edit_spaxel is not None:
            # Edit mode: REPLACE the region under the drawn range, in place.
            # x-range is locked to base, so fit over the REGION's range with a
            # matching domain (so stored coefs evaluate correctly there).
            rid = self._region_id_at(0.5 * (x1 + x2))
            if rid is None:
                rid = self._region_id_at(x1)
            if rid is None:
                self._set_spectrum_hint('Polynomial range was not inside an existing region.')
                self.spectrum_canvas.draw_idle()
                return
            reg = df_cont.loc[np.int64(df_cont['region_ID']) == np.int64(rid)]
            rx1 = float(reg['x1'].item()); rx2 = float(reg['x2'].item())
            mm = (xx >= rx1) & (xx <= rx2) & np.isfinite(yy)
            if np.count_nonzero(mm) < 2:
                print("Polynomial region too narrow / no data.")
                self.spectrum_canvas.draw_idle()
                return
            deg = int(max(1, min(self._poly_default_degree, np.count_nonzero(mm) - 1)))
            try:
                cheb = np.polynomial.Chebyshev.fit(xx[mm], yy[mm], deg, domain=[rx1, rx2])
                coefs = [float(c) for c in cheb.coef]
            except Exception as e:
                print(f"Polynomial fit failed: {e}")
                return
            self._replace_region_continuum(rid, 'poly', poly_coef=coefs, poly_degree=deg)
            self._mark_init_guess_spaxel()
            self._persist_edit_override()
            self._redraw_edit_model()
            return

        m = (xx >= x1) & (xx <= x2) & np.isfinite(yy)
        if np.count_nonzero(m) < 2:
            print("Polynomial range too narrow / no data.")
            self.spectrum_canvas.draw_idle()
            return
        xr, yr = xx[m], yy[m]

        degree = int(max(1, min(self._poly_default_degree, np.count_nonzero(m) - 1)))
        try:
            cheb = np.polynomial.Chebyshev.fit(xr, yr, degree, domain=[x1, x2])
            coefs = [float(c) for c in cheb.coef]
        except Exception as e:
            print(f"Polynomial seed fit failed: {e}")
            return

        # Draw the seeded continuum and register the region.
        xs = np.linspace(x1, x2, 400)
        ys = self._eval_poly(coefs, x1, x2, xs)
        poly_line, = self.spectrum_ax.plot(xs, ys, color='lime', lw=1, zorder=4)

        region_id = len(df_cont)
        data_cont = {'Continuum Name': ['Polynomial'],
                     'x1': [round(x1, 4)], 'x2': [round(x2, 4)],
                     'Slope_0': [np.nan], 'Intercept_0': [np.nan],
                     'Slope_fit': [np.nan], 'Intercept_fit': [np.nan],
                     'region_ID': [region_id], 'lineactor': [poly_line],
                     'cont_type': ['poly'],
                     'knots_x': [[]], 'knots_y_0': [[]], 'knots_y_fit': [[]],
                     'poly_degree': [degree], 'poly_coef_0': [coefs], 'poly_coef_fit': [[]]}
        df_cont_new = pd.DataFrame(data_cont)
        if len(df_cont) == 0:
            df_cont = df_cont_new
        else:
            df_cont = pd.concat([df_cont, df_cont_new], ignore_index=True)

        self.spectrum_canvas.draw_idle()
        self._ensure_fit_params_open_and_add_region()
        self._mark_init_guess_spaxel()

    def start_gaussian_adjustment(self, region_ID):
        """Initialize Gaussian drawing when 'G' is pressed, linked to mouse motion."""
        if self.gaussian_active:
            # If Gaussian adjustment is already active, finalize it
            self.gaussian_active = False
            return  
        
        self.gaussian_active = True
        
        # Retrieve the line associated with frame_id
        line_obj = df_cont.loc[df_cont["region_ID"] == region_ID, 'lineactor'].item()
    
        if not isinstance(line_obj, plt.Line2D):
            print(f"Error: No valid line object found.")
            self.gaussian_active = False  # don't leave a half-started state for the next 'G'
            return

        # Store the line and initialize Gaussian parameters
        self.active_line = line_obj
        region = df_cont.loc[df_cont["region_ID"] == region_ID]
        self.x1, self.x2 = region["x1"].item(), region["x2"].item()
        self.m, self.b = region["Slope_0"].item(), region["Intercept_0"].item()
        # Keep the region slice so the continuum baseline (linear or spline) can
        # be evaluated while the Gaussian is dragged.
        self._gauss_region = region

        # Capture cursor position for Gaussian center
        if self.spectrum_cursor_pos:
            self.gaussian_x0, _ = self.spectrum_cursor_pos  # x0 is fixed at cursor position
    
        # self.gaussian_sigma = 5  # Initial sigma
        # self.gaussian_amplitude = 1  # Initial amplitude
        self.gaussian_sigma = 20 * abs(wavelengths[1]-wavelengths[0])
        self.gaussian_amplitude = 0.1 * (np.diff(self.spectrum_ax.get_ylim())[0])
    
        # Store Gaussian component lines for individual display
        self.gaussian_component_lines = []
    
        # Set flag to indicate active adjustment
        self.gaussian_active = True
    
        # Connect the mouse move event
        self.spectrum_canvas.mpl_connect("motion_notify_event", self.update_gaussian_dynamic)
    
    
    def update_gaussian_dynamic(self, event):
        """Update the Gaussian shape dynamically based on cursor movement."""
        if not self.gaussian_active or event.inaxes != self.spectrum_ax:
            return
    
        # Adjust sigma (horizontal motion) and amplitude (vertical motion)
        dx = event.xdata - self.gaussian_x0
        dy = event.ydata
    
        self.gaussian_sigma = max(0.0001, abs(dx))  # Sigma changes with horizontal movement
    
        # Compute the continuum level at the Gaussian's center position
        # (linear or spline baseline for this region).
        _reg = getattr(self, '_gauss_region', None)
        y_continuum_x0 = float(self._region_baseline(_reg, np.array([self.gaussian_x0]))[0])

        # Adjust amplitude so that peak of the Gaussian reaches dy
        self.gaussian_amplitude = dy - y_continuum_x0#max(1E-20, dy - y_continuum_x0)

        # Generate updated Gaussian + continuum baseline
        x_vals = np.linspace(self.x1, self.x2, 1000)
        y_line = self._region_baseline(_reg, x_vals)  # baseline (without Gaussians)
    
        # Clear existing individual component lines
        while self.gaussian_component_lines:
            line = self.gaussian_component_lines.pop()
            line.remove()

        # Existing Gaussians are shown GREY for reference only while a new one is
        # being placed — they are NOT summed into the live model until the user
        # presses 'g' a second time to lock the new line.
        for _, row in df.iterrows():
            y_gaussian = row["Amp_0"] * np.exp(-((x_vals - row["Centroid_0"]) ** 2) / (2 * row["Sigma_0"] ** 2))
            component_line, = self.spectrum_ax.plot(
                x_vals, y_gaussian + y_line, color='#888888', alpha=0.45,
                linestyle='--', linewidth=1)
            self.gaussian_component_lines.append(component_line)

        # The new Gaussian being placed: prominent orange dashed.
        y_gaussian_new = self.gaussian_amplitude * np.exp(-((x_vals - self.gaussian_x0) ** 2) / (2 * self.gaussian_sigma ** 2))
        new_component_line, = self.spectrum_ax.plot(x_vals, y_gaussian_new + y_line, color='#d7801a', linestyle='--', linewidth=1)
        self.gaussian_component_lines.append(new_component_line)

        # Live model = continuum + the new Gaussian only.
        y_new = y_line + y_gaussian_new

        # Update the existing line object for the summed model
        self.active_line.set_data(x_vals, y_new)
        self._update_residual_panel()

        # Redraw dynamically
        self.spectrum_ax.figure.canvas.draw_idle()





    def save_gaussian(self, region_ID):
        global df
        """Save final Gaussian parameters to df_cont"""

        if self._edit_spaxel is not None:
            # Edit mode: snap to the NEAREST existing line in this region (by
            # centroid) and re-specify its initial guess — never add a line.
            # Use positional indexing: df can carry duplicate index labels
            # (built via pd.concat without ignore_index), so .loc[label] would
            # match multiple rows and collapse all lines to one parameter set.
            reg = df[np.int64(df['region_ID']) == np.int64(region_ID)]
            if len(reg) == 0:
                return
            cens = reg['Centroid_0'].astype(float).to_numpy()
            pos = int(np.argmin(np.abs(cens - float(self.gaussian_x0))))
            nearest_lid = float(reg['Line_ID'].to_numpy()[pos])
            mask = ((np.int64(df['region_ID']) == np.int64(region_ID)) &
                    (df['Line_ID'].astype(float) == nearest_lid))
            df.loc[mask, 'Amp_0']      = self.gaussian_amplitude
            df.loc[mask, 'Centroid_0'] = self.gaussian_x0
            df.loc[mask, 'Sigma_0']    = self.gaussian_sigma
            self._mark_init_guess_spaxel()
            self._persist_edit_override()
            self._redraw_edit_model()
            return

        if len(df) == 0:
            line_id = 0
        else:
            line_id = np.max(np.int64(df['Line_ID']))+1
        
        # Auto-identify the line using the line library and source redshift
        _z        = df_obs.loc[0, 'redshift'] if len(df_obs) > 0 else ''
        _ion, _rest_wav = _identify_line(self.gaussian_x0, _z)
        # Build base name: ion + rest wavelength subscript
        if _ion and np.isfinite(_rest_wav):
            _base_name = line_name_for(_ion, _rest_wav)
        elif _ion:
            _base_name = _ion
        else:
            _base_name = f'Line {len(df.loc[df["region_ID"]==region_ID])}'
        # If the base name already exists in df, append _b, _c, _d … to disambiguate
        existing_names = set(df['Line_Name'].astype(str).tolist())
        _line_name = _base_name
        if _line_name in existing_names:
            for _letter in 'bcdefghijklmnopqrstuvwxyz':
                _candidate = f'{_base_name}_{_letter}'
                if _candidate not in existing_names:
                    _line_name = _candidate
                    break
        _rest_wav_store = _rest_wav if np.isfinite(_rest_wav) else np.nan

        df_new = pd.DataFrame({'Line_ID': [line_id],
                'Line_Name': [_line_name],
                'SNR': [0],
                'Rest Wavelength': [_rest_wav_store],
                'Amp_0': [self.gaussian_amplitude],
                'Amp_0_lowlim': [0],
                'Amp_0_highlim': [np.inf],
                'Centroid_0': [self.gaussian_x0],
                'Centroid_0_lowlim': [-np.inf],
                'Centroid_0_highlim': [np.inf],
                'Sigma_0': [self.gaussian_sigma],
                'Sigma_0_lowlim': [0],
                'Sigma_0_highlim': [np.inf],
                'Amp_fit': [np.nan],
                'Centroid_fit': [np.nan],
                'Sigma_fit': [np.nan],
                'region_ID': [region_ID],
                'curveactor': [self.active_line]})
        
        
        
        
        df = pd.concat([df,df_new])

        # Mark this spaxel with a blue square on the cube viewport
        if self.current_spaxel is not None:
            self._init_guess_spaxel = (int(self.current_spaxel[0]), int(self.current_spaxel[1]))
            if self._blue_rect is not None:
                self._place_spaxel_box(self._blue_rect, *self._init_guess_spaxel)
                self._blue_rect.set_visible(True)
                self.canvas.draw_idle()

        self.fit_params_window.on_addline_button_click(df,frame_id=region_ID)
        
        
        
    def _region_baseline(self, region, x_vals, use_fit=False, xy=None):
        """Continuum baseline y over x_vals for a single-row df_cont `region`
        slice. Branches on cont_type: linear → slope·x+intercept; spline →
        interpolating spline through the knots; stellar → pPXF optimal template
        broadened by the LOSVD. use_fit selects the fitted params (Slope_fit /
        knots_y_fit) when available, else the initial guess. `xy` selects which
        spaxel's cached optimal template to use for a stellar region.
        """
        x_vals = np.asarray(x_vals, dtype=float)
        if region is None or len(region) == 0:
            return np.zeros_like(x_vals)
        ctype = 'linear'
        if 'cont_type' in region.columns:
            try:
                ctype = str(region['cont_type'].item())
            except Exception:
                ctype = 'linear'
        if ctype == 'stellar':
            return self._stellar_baseline(region, x_vals, use_fit=use_fit, xy=xy)
        if ctype == 'spline':
            kx = _as_float_list(region['knots_x'].item())
            ky0 = _as_float_list(region['knots_y_0'].item())
            ky_fit = _as_float_list(region['knots_y_fit'].item()) if 'knots_y_fit' in region.columns else []
            ky = ky_fit if (use_fit and len(ky_fit) == len(kx) and len(ky_fit) > 0) else ky0
            return self._eval_spline(kx, ky, x_vals)
        if ctype == 'poly':
            x1 = float(region['x1'].item()); x2 = float(region['x2'].item())
            c0 = _as_float_list(region['poly_coef_0'].item())
            cfit = _as_float_list(region['poly_coef_fit'].item()) if 'poly_coef_fit' in region.columns else []
            coefs = cfit if (use_fit and len(cfit) > 0) else c0
            return self._eval_poly(coefs, x1, x2, x_vals)
        # Linear
        if use_fit:
            m = np.float64(region['Slope_fit'].item()); b = np.float64(region['Intercept_fit'].item())
        else:
            m = np.float64(region['Slope_0'].item()); b = np.float64(region['Intercept_0'].item())
        return m * x_vals + b

    def _ensure_stellar_cache(self, x, y, rid):
        """Lazily compute & cache the pPXF optimal template for spaxel (x,y),
        region `rid`, if it is absent. The parallel cube fit stores kinematics
        only (df_stellar drives the maps), so a spaxel's optimal template is
        recomputed on demand here the first time its stellar baseline is drawn.
        No-op if already cached or pPXF/data unavailable."""
        key = (int(x), int(y), int(rid))
        if (STELLAR_CACHE.get(key) is not None or hcppxf is None
                or FITS_DATA is None or 'cont_type' not in df_cont.columns):
            return
        reg = df_cont[(np.int64(df_cont['region_ID']) == np.int64(rid)) &
                      (df_cont['cont_type'] == 'stellar')]
        if len(reg) == 0:
            return
        r = reg.iloc[0]
        try:
            library = str(r['stellar_library'])
            fit_range = (float(r['x1']), float(r['x2']))
            moments = int(r['stellar_moments']) if pd.notna(r.get('stellar_moments')) else 2
            z = _safe_float(df_obs.loc[0, 'redshift']) if len(df_obs) else 0.0
            z = 0.0 if not np.isfinite(z) else z
            R = resolving_power_for_templates()
            spectrum = np.nan_to_num(self.get_spectrum_at_spaxel(int(x), int(y)))
            velscale, lam_rest = hcppxf.galaxy_velscale(wavelengths, z, fit_range)
            lib = _STELLAR_LIBS.get(library) or hcppxf.TemplateLibrary(library).load()
            _STELLAR_LIBS[library] = lib
            lib.prepare(velscale, R, lam_rest)
            mask = (df['Centroid_0'].astype(float).to_numpy()
                    if len(df) > 0 and 'Centroid_0' in df.columns else ())
            res = hcppxf.fit_stellar(spectrum, wavelengths, z, R, lib,
                                     fit_range=fit_range, mask_centroids=mask,
                                     moments=moments, degree=-1, mdegree=10,
                                     sigma_guess=150.0, velscale=velscale)
            STELLAR_CACHE[key] = res['cache']
        except Exception as e:
            print(f"lazy stellar cache failed for ({x},{y},{rid}): {e}")

    def _stellar_baseline(self, region, x_vals, use_fit=False, xy=None):
        """Stellar continuum baseline for a 'stellar' region: the cached pPXF
        optimal template broadened by the region's LOSVD (V, σ, h3, h4) and scaled.
        Falls back to zeros if the optimal-template cache for this spaxel is absent."""
        if hcppxf is None:
            return np.zeros_like(x_vals)
        # Cache is keyed per (spaxel, region) so several stellar regions in the
        # same spaxel each keep their own optimal template.
        try:
            rid = int(np.int64(region['region_ID'].iloc[0]))
        except Exception:
            rid = None
        xy_key = None
        if xy is not None:
            xy_key = (int(xy[0]), int(xy[1]))
        elif self.current_spaxel is not None:
            xy_key = (int(self.current_spaxel[0]), int(self.current_spaxel[1]))
        cache = None
        if use_fit and xy_key is not None and rid is not None:
            # The baseline the parallel cube fit actually subtracted, if it was
            # kept: exact, and no pPXF on hover.
            stored = STELLAR_BASELINES.get((xy_key[0], xy_key[1], rid))
            if stored is not None and wavelengths is not None:
                i0, base = stored
                lam = np.asarray(wavelengths, float)[i0:i0 + len(base)]
                return np.interp(np.asarray(x_vals, float), lam, base.astype(float),
                                 left=0.0, right=0.0)
        if xy_key is not None and rid is not None:
            # Lazily (re)compute this spaxel/region's optimal template if a
            # parallel fit stored kinematics only.
            self._ensure_stellar_cache(xy_key[0], xy_key[1], rid)
            cache = STELLAR_CACHE.get((xy_key[0], xy_key[1], rid))
        if cache is None:
            return np.zeros_like(x_vals)
        # Each spaxel's cache carries its OWN kinematics (set by pPXF, updated on
        # manual cell edits) — use them so every spaxel renders correctly during
        # cube fits and navigation. Fall back to the region's df_cont cells.
        r = region.iloc[0] if hasattr(region, 'iloc') else region
        sfx = 'fit' if use_fit and np.isfinite(_safe_float(r.get('stellar_V_fit'))) else '0'
        V = _safe_float(cache.get('V', r.get(f'stellar_V_{sfx}')))
        sig = _safe_float(cache.get('sigma', r.get(f'stellar_sigma_{sfx}')))
        h3 = _safe_float(cache.get('h3', r.get(f'stellar_h3_{sfx}'))) or 0.0
        h4 = _safe_float(cache.get('h4', r.get(f'stellar_h4_{sfx}'))) or 0.0
        scale = _safe_float(cache.get('scale', r.get(f'stellar_scale_{sfx}')))
        if not (np.isfinite(V) and np.isfinite(sig) and np.isfinite(scale)):
            return np.zeros_like(x_vals)
        try:
            y = hcppxf.eval_stellar_baseline(cache, V, sig, h3, h4, scale, x_vals)
        except Exception as e:
            print(f"stellar baseline eval failed: {e}")
            return np.zeros_like(x_vals)
        return np.nan_to_num(y)

    def _schedule_stellar_overlay(self, x, y):
        """Draw (x, y)'s fitted overlay after the cursor has rested there 250 ms.

        Used when the overlay needs a pPXF re-fit to rebuild the stellar baseline:
        sweeping across the cube restarts the timer, so only the spaxel the user
        stops on pays for it."""
        self._stellar_overlay_target = (x, y)
        timer = getattr(self, '_stellar_overlay_timer', None)
        if timer is None:
            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._run_stellar_overlay)
            self._stellar_overlay_timer = timer
        timer.start(250)

    def _run_stellar_overlay(self):
        target = getattr(self, '_stellar_overlay_target', None)
        if target is None or self.current_spaxel != target or self.fit_params_window is None:
            return   # the cursor moved on; that spaxel will schedule its own
        x, y = target
        if isinstance(df_cont, pd.DataFrame) and 'cont_type' in df_cont.columns:
            for rid in df_cont.loc[df_cont['cont_type'] == 'stellar', 'region_ID']:
                self._ensure_stellar_cache(x, y, int(np.int64(rid)))
        self.update_buttons(x, y)

    def rebuild_plot(self,region_ID, from_file, show_init, show_fit, x, y):
        """used after deleting emission line, adding new line, or editing line"""
        global df, df_cont
        
        region = df_cont.loc[np.int64(df_cont["region_ID"]) == np.int64(region_ID)]
        # '''
        
        if show_init == True:
            self.x1 = np.float64(region["x1"].item())
            self.x2 = np.float64(region["x2"].item())
            # Linear m/b kept for backward compat (unused for spline rows).
            self.m = np.float64(region["Slope_0"].item())
            self.b = np.float64(region["Intercept_0"].item())

            # Generate updated Gaussian + continuum baseline (linear/spline/stellar)
            x_vals = np.linspace(self.x1, self.x2, 1000)
            y_line = self._region_baseline(region, x_vals, use_fit=False, xy=(x, y))
            
            # '''
            gaussians = df.loc[np.int64(df["region_ID"]) == region_ID]

            # Recompute all Gaussians from scratch (prevents runaway summing)
            y_gaussian_total = np.zeros_like(x_vals)

            # Sum over all existing Gaussians in df
            i = 0
            for _, row in gaussians.iterrows():
                row['Amp_0'] = np.float64(row['Amp_0'])
                row['Centroid_0'] = np.float64(row['Centroid_0'])
                row['Sigma_0'] = np.float64(row['Sigma_0'])
                gaussian = row["Amp_0"] * np.exp(-((x_vals - row["Centroid_0"]) ** 2) / (2 * row["Sigma_0"] ** 2))
                new_curve, = self.spectrum_ax.plot(x_vals, gaussian+y_line, color='#d7801a', lw=1,linestyle='--')
                df.loc[(np.int64(df['region_ID']==region_ID)) & (df['Line_ID'] == i), 'curveactor'] = new_curve
                y_gaussian_total += gaussian
                i = i+1


            # Final y-values
            y_new = y_line + y_gaussian_total

            # Update the existing line object
            if from_file == False:
                line_obj = df_cont.loc[np.int64(df_cont["region_ID"]) == region_ID, 'lineactor'].item()
                if line_obj is not None:  # None in edit mode; fresh curve drawn below
                    line_obj.set_data(x_vals, y_new)


            new_line, = self.spectrum_ax.plot(x_vals, y_new, color='lime', lw=1)
            df_cont.loc[np.int64(df_cont["region_ID"]) == region_ID, 'lineactor'] = new_line  # Update reference


        if show_fit == True:
            # Model definition for this region (continuum type lives in df_cont).
            _model_reg = df_cont.loc[np.int64(df_cont['region_ID']) == int(region_ID)]
            _is_stellar = (len(_model_reg) > 0 and 'cont_type' in df_cont.columns
                           and str(_model_reg.iloc[0]['cont_type']) == 'stellar')
            # Fitted emission-line rows for this spaxel/region (may be empty).
            if isinstance(df_fit, pd.DataFrame) and len(df_fit) > 0 and 'spaxel_x' in df_fit.columns:
                region = df_fit.loc[(df_fit['spaxel_x'].astype(int) == int(x)) &
                                    (df_fit['spaxel_y'].astype(int) == int(y)) &
                                    (df_fit['region_ID'].astype(int) == int(region_ID))]
            else:
                region = df_fit.iloc[0:0] if isinstance(df_fit, pd.DataFrame) else pd.DataFrame()

            if _is_stellar:
                # Stellar baseline from the cached optimal template; draw it even
                # if no emission lines were fit for this spaxel.
                _skey = (int(x), int(y), int(region_ID))
                has_cache = (STELLAR_CACHE.get(_skey) is not None
                             or STELLAR_BASELINES.get(_skey) is not None)
                if not has_cache and len(region) == 0:
                    return
                if not has_cache and getattr(self, '_hover_active', False):
                    # Nothing stored for this spaxel (e.g. a session saved before
                    # baselines were kept): building it runs pPXF (~170 ms), so do
                    # it only once the cursor rests here, not on every spaxel swept.
                    self._schedule_stellar_overlay(int(x), int(y))
                    return
                self.x1 = float(_model_reg.iloc[0]['x1'])
                self.x2 = float(_model_reg.iloc[0]['x2'])
                x_vals = np.linspace(self.x1, self.x2, 1000)
                self.m, self.b = np.nan, np.nan
                y_line = np.nan_to_num(self._stellar_baseline(
                    _model_reg, x_vals, use_fit=True, xy=(x, y)))
            else:
                if len(region) == 0:
                    return  # no fit data for this spaxel/region (e.g. below SNR cut)
                _pfx = fit_row_cont_prefix(region.iloc[0], region_ID, df_cont)
                self.x1 = np.float64(region.iloc[0][_pfx + "x_start"].item())
                self.x2 = np.float64(region.iloc[0][_pfx + "x_end"].item())
                x_vals = np.linspace(self.x1, self.x2, 1000)
                _ctype_col = _pfx + "cont_type"
                _ctype = str(region.iloc[0][_ctype_col]) if _ctype_col in region.columns else 'linear'
                if _ctype == 'poly':
                    coefs = _as_float_list(region.iloc[0][_pfx + "poly_coef_fit"])
                    self.m, self.b = np.nan, np.nan
                    y_line = self._eval_poly(coefs, self.x1, self.x2, x_vals)
                elif _ctype == 'spline':
                    kx = _as_float_list(region.iloc[0][_pfx + "knots_x"])
                    ky = _as_float_list(region.iloc[0][_pfx + "knots_y_fit"])
                    self.m, self.b = np.nan, np.nan
                    y_line = self._eval_spline(kx, ky, x_vals)
                else:
                    self.m = np.float64(region.iloc[0][_pfx + "slope_fit"].item())
                    self.b = np.float64(region.iloc[0][_pfx + "intercept_fit"].item())
                    y_line = self.m * x_vals + self.b  # The baseline (without Gaussians)
            
            # '''
            # gaussians = df.loc[np.int64(df["region_ID"]) == region_ID]
    
            # Recompute all Gaussians from scratch (prevents runaway summing)
            y_gaussian_total = np.zeros_like(x_vals)

            # Sum over all existing Gaussians in df
            for _, row in region.iterrows():
                row['amp_fit'] = np.float64(row['amp_fit'])
                row['cen_fit'] = np.float64(row['cen_fit'])
                row['sigma_fit'] = np.float64(row['sigma_fit'])
                plotcolor = row['color']
                y_gaussian = row["amp_fit"] * np.exp(-((x_vals - row["cen_fit"]) ** 2) / (2 * row["sigma_fit"] ** 2))
                y_gaussian_total += y_gaussian
                fit_component, = self.spectrum_ax.plot(x_vals,y_line+y_gaussian,lw=1,linestyle='--',color=plotcolor)


            # Final y-values
            y_new = y_line + y_gaussian_total

            # Update the existing line object
            if from_file == False:
                line_obj = df_cont.loc[np.int64(df_cont["region_ID"]) == np.int64(region_ID), 'lineactor'].item()
                if line_obj is not None:  # None in edit mode; fresh curve drawn below
                    line_obj.set_data(x_vals, y_new)


            new_line, = self.spectrum_ax.plot(x_vals, y_new, color='red', lw=0.5)
            df_cont.loc[np.int64(df_cont["region_ID"]) == region_ID, 'lineactor'] = new_line  # Update reference

            # ── Push fitted values into the parameter buttons ─────────────
            if self.fit_params_window is not None:
                fp = self.fit_params_window
                for _, frow in region.iterrows():
                    lid = np.int64(frow['LineID'])
                    prefix = str(lid)
                    _map = {
                        f'{prefix}~Amp_fit':      frow.get('amp_fit', np.nan),
                        f'{prefix}~Centroid_fit': frow.get('cen_fit', np.nan),
                        f'{prefix}~v_fit':        frow.get('vel_fit', np.nan),
                        # σ_fit shown as velocity dispersion (km/s) via fitted centroid
                        f'{prefix}~Sigma_fit':    sigma_wl_to_kms(frow.get('sigma_fit', np.nan),
                                                                  frow.get('cen_fit', np.nan)),
                    }
                    for btn_name, val in _map.items():
                        key = (np.int64(region_ID), btn_name)
                        if key in fp.buttons_dict:
                            try:
                                fval = float(val)
                                txt = f"{fval:.4g}" if np.isfinite(fval) else "—"
                            except (TypeError, ValueError):
                                txt = "—"
                            fp.buttons_dict[key].setText(txt)

        self._update_residual_panel()
        self._refresh_spectrum_hud()
        self.spectrum_ax.figure.canvas.draw_idle()
        
        
        
    def get_line_region(self, x_cursor):
        """Check if cursor is within x1, x2 of any existing lines"""
        for index, row in df_cont.iterrows():
            if row["x1"] <= x_cursor <= row["x2"]:
                return row  # Return the matching line's data
        return None

                
    # Percentile clip levels shared by the cube and sky-layer stretch menus.
    _STRETCH_PCT = hcsky.STRETCH_PCT

    def _stretch_limits(self, data, name):
        """Return (vmin, vmax) for a named stretch: a percentile clip from
        _STRETCH_PCT or 'zscale' (DS9/IRAF). One definition, in HyperCube_Sky,
        so the cube and every sky layer clip the same way."""
        return hcsky.stretch_limits(data, name)

    def draw_image(self, data, cmap, scale, from_fits=False):
        """Generates and displays the white-light image in the left panel."""
        # Which fit-parameter map (region, 'LineID~column') is on screen; None
        # for anything else. A rotate/flip redraw re-enters with the same field.
        if not getattr(self, '_applying_transform', False):
            shown = getattr(self, '_drawing_param_map', None)
            if shown != getattr(self, '_shown_param_map', None):
                self._shown_param_map = shown
                fp = getattr(self, 'fit_params_window', None)
                if fp is not None and hasattr(fp, 'sync_map_buttons'):
                    fp.sync_map_buttons()
        self._last_cmap  = cmap
        self._last_scale = scale
        if from_fits:
            self._quality_map_label = None
        # Only update _last_data when called from a real data load (not from
        # _cube_redraw_transformed, which passes already-transformed 2D data).
        # _cube_redraw_transformed sets _applying_transform=True before calling.
        #
        # `_last_from_fits` describes `_last_data`, so it moves with it. Updating
        # it unconditionally left the flag saying "2D" while the cached array was
        # still the 3D cube, and the next transform fed that cube straight to
        # imshow: rotating and then flipping raised "Invalid shape (nchan, ny,
        # nx) for image data". Any two consecutive viewport transforms did it.
        if not getattr(self, '_applying_transform', False):
            self._last_data = data
            self._last_from_fits = from_fits
            # Cache the original 2D shape for coord inverse transform
            if from_fits and hasattr(data, 'ndim') and data.ndim == 3:
                self._cube_orig_shape = (data.shape[1], data.shape[2])  # (ny, nx)
            elif not from_fits and hasattr(data, 'ndim') and data.ndim == 2:
                self._cube_orig_shape = data.shape
        # Drawing the cube itself (white-light image) means no fit map is on
        # screen any more, so there is nothing for a later fit to re-render.
        if from_fits:
            self._map_refresher = None
            self._cbar_label = f'flux [{flux_unit_str()}]'
        global npix_x, npix_y
        if from_fits:
            image = np.nansum(data, axis=0).astype(np.float64)
            npix_x = np.shape(image)[0]
            npix_y = np.shape(image)[1]
        else:
            image = np.array(data, dtype=np.float64)

        # Every field shown here — white light, channel map, fit or quality map —
        # arrives in the cube's original orientation. Keep the user's rotate /
        # flip: draw the transformed version (_last_data above stays original,
        # which is what the spaxel lookup and the next transform expect).
        if (not getattr(self, '_applying_transform', False)
                and (getattr(self, '_cube_rotation', 0) % 4 or getattr(self, '_cube_flip_h', False)
                     or getattr(self, '_cube_flip_v', False))):
            self._cube_redraw_transformed()
            return

        # ── Apply spatial mask, if one is active ──────────────────────
        # _spaxel_mask is a boolean (ny, nx) array: True = hidden. It is
        # applied to every displayed field (white-light or any parameter /
        # quality map) so masked spaxels read as NaN (transparent).
        _smask = getattr(self, '_spaxel_mask', None)
        if _smask is not None and getattr(self, '_applying_transform', False):
            _smask = self._cube_view_2d(_smask)      # the image arrives rotated / flipped
        if _smask is not None and hasattr(image, 'shape') \
                and image.ndim == 2 and _smask.shape == image.shape:
            image = np.where(_smask, np.nan, image)

        # The values the user is actually looking at, before the transfer
        # function and clipping distort them. The cursor readout must quote
        # these — a log-stretched or clipped number is not the measurement.
        try:
            self._display_values = np.array(image, dtype=np.float64, copy=True)
        except Exception:
            self._display_values = None

        # ── Apply transfer function (scale) ───────────────────────────
        # Prefer toolbar setting; fall back to passed-in scale arg
        tf = getattr(self, 'scale_combo', None)
        tf_name = tf.currentText() if tf else scale

        # Shift to positive before non-linear transforms
        min_val = np.nanmin(image)
        if min_val < 0:
            image = image - min_val

        if tf_name == 'Log':
            image = np.log10(np.where(image > 0, image, np.nan))
        elif tf_name == 'Square root':
            image = np.sqrt(np.where(image >= 0, image, np.nan))
        elif tf_name == 'Squared':
            image = image ** 2
        elif tf_name == 'Asinh':
            scale_factor = np.nanpercentile(image, 99) or 1.0
            image = np.arcsinh(image / scale_factor)
        # Linear: no transform

        # ── Apply stretch (clip level) ────────────────────────────────
        st = getattr(self, 'stretch_combo', None)
        st_name = st.currentText() if st else 'minmax'

        if st_name == 'manual':
            vmin = getattr(self, '_manual_vmin', np.nanmin(image))
            vmax = getattr(self, '_manual_vmax', np.nanmax(image))
        else:
            vmin, vmax = self._stretch_limits(image, st_name)

        # Preserve the current viewport across a re-render of the same field so
        # that changing scale/stretch/colormap (or reloading the background)
        # doesn't snap the zoom back to 100%. Only restore when the new image
        # has the same dimensions — a fresh load or a 90° rotation changes the
        # shape and should reset to the default fit.
        if not from_fits and self._cube_update_in_place(image, cmap, vmin, vmax):
            return

        prev_xlim = prev_ylim = prev_shape = None
        if getattr(self, 'ax', None) is not None and self.ax.images:
            _cube_prev = getattr(self, '_cube_artist', None)
            if _cube_prev is not None and _cube_prev.axes is self.ax:
                prev_xlim = self.ax.get_xlim()
                prev_ylim = self.ax.get_ylim()
                prev_shape = _cube_prev.get_array().shape[:2]

        self.canvas.figure.clear()
        self.ax = self.canvas.figure.add_subplot(111)
        _im = self.ax.imshow(image, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        # THE cube image. Everything that must act on the cube and not on a sky
        # layer (brightness/contrast drag, opacity, viewport restore) uses this.
        self._cube_artist = _im
        self._sky_artists = []   # the axes were just cleared
        apply_mpl_qss_style(self.canvas.figure, self.ax, None)
        self.ax.grid(False)  # No grid on the cube image

        # ── Colorbar ─────────────────────────────────────────────────────
        # A map of velocities or χ² is unreadable without a scale. Drawn from
        # the same artist so it always matches the clipping/stretch applied
        # above, and given its own axes so the image keeps its aspect ratio.
        self.cbar = None
        try:
            cax = self.ax.inset_axes([1.02, 0.0, 0.035, 1.0])
            self.cbar = self.canvas.figure.colorbar(_im, cax=cax)
            _lbl = getattr(self, '_cbar_label', None)
            if _lbl:
                self.cbar.set_label(_lbl, fontsize=ui_fs(8))
            _fg = '#94a3b8'
            self.cbar.ax.tick_params(labelsize=ui_fs(7), colors=_fg, which='both')
            self.cbar.outline.set_edgecolor('#2b3242')
            if self.cbar.ax.yaxis.label is not None:
                self.cbar.ax.yaxis.label.set_color(_fg)
        except Exception as e:
            # A colorbar is a nicety; never let it stop the image drawing.
            print(f'Colorbar skipped: {type(e).__name__}: {e}')

        # Restore the saved viewport before any overlays are redrawn so the
        # background-overlay restore picks up the correct (zoomed) limits.
        if prev_xlim is not None and prev_shape == image.shape[:2]:
            self.ax.set_xlim(prev_xlim)
            self.ax.set_ylim(prev_ylim)
        # Margins in pixels so the colorbar and its label stay on the canvas.
        self._layout_cube_figure()

        # Selected-spaxel marker. The axes were just cleared, so this is a fresh
        # patch — it must be put back where the selection actually is, otherwise
        # every redraw (a scale change, a mask, a Rectify pass) silently loses
        # the user's selection box.
        self.red_rect = patches.Rectangle((0, 0), 1, 1, linewidth=1.5,
                                          edgecolor='#cc2222' if getattr(self, 'locked', False)
                                          else '#d7801a',
                                          facecolor='none', visible=False)
        self.ax.add_patch(self.red_rect)
        _cur = getattr(self, 'current_spaxel', None)
        if _cur is not None:
            try:
                self._place_spaxel_box(self.red_rect, int(_cur[0]), int(_cur[1]))
                self.red_rect.set_visible(True)
            except (TypeError, ValueError, IndexError):
                pass
        self._blue_rect = patches.Rectangle((0, 0), 1, 1, linewidth=2.0, edgecolor='#4fc3f7', facecolor='none', visible=False)
        self.ax.add_patch(self._blue_rect)
        # Restore blue rect position if an init-guess spaxel was previously set
        if getattr(self, '_init_guess_spaxel', None) is not None:
            _ix, _iy = self._init_guess_spaxel
            self._place_spaxel_box(self._blue_rect, _ix, _iy)
            self._blue_rect.set_visible(True)

        # Overlay text for spaxel info (top-left corner of the image axes)
        self.spaxel_info_text = self.ax.text(
            0.01, 0.99, self._map_readout().rstrip('\n'),
            transform=self.ax.transAxes,
            verticalalignment='top', horizontalalignment='left',
            fontsize=ui_fs(8), color='white',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.5, edgecolor='none')
        )
        # The hover box and readout are "animated": a full redraw leaves them
        # out and _on_cube_draw saves everything else as a background, so a
        # hover restores that and draws just these two (_cube_blit_overlays)
        # instead of re-rendering the cube and every sky layer.
        self.red_rect.set_animated(True)
        self.spaxel_info_text.set_animated(True)
        self._cube_bg = None
        # Redraw the sky layers on the fresh axes (also sets the cube's alpha
        # and stack position). Cheap when there are none.
        self._render_sky_layers(redraw=False)

        # The S/N contour is a display preference, so it is restored here with
        # the other overlays rather than being lost to whatever caused this
        # redraw. `_snr_contour` refers to artists on the cleared axes, so drop
        # the stale handle before redrawing.
        self._snr_contour = None
        self.draw_snr_contour(redraw=False)

        # Per-spaxel overlays live on the axes too: re-apply them after the clear,
        # so switching maps keeps them (the edited boxes used to vanish here).
        self._edited_overlay_patches = []
        self._prior_overlay_artist = None
        if getattr(self, '_edited_overlay_on', False):
            self._draw_edited_overlay()
        if getattr(self, '_prior_overlay_on', False):
            self._draw_prior_overlay(redraw=False)

        self._drawn_cbar_label = getattr(self, '_cbar_label', None)
        self._refresh_cube_hud()
        self.canvas.draw()

    def _cube_update_in_place(self, image, cmap, vmin, vmax):
        """Swap the pixels of the cube image already on screen, when the new
        field has the same shape — a channel-map step, a scale/stretch change.

        The full redraw clears the figure and rebuilds the axes, colorbar, markers
        and every sky layer (each re-composited at up to 3000 px a side): ~0.3 s
        a step with a large sky layer, all for an unchanged background. Here only
        the cube image, its colorbar and the readout change, and the redraw is
        draw_idle, so a fast back-and-forth drag coalesces into a few redraws
        instead of queueing one per mouse event. Returns False (→ full redraw)
        whenever anything else would differ."""
        art = getattr(self, '_cube_artist', None)
        ax = getattr(self, 'ax', None)
        cbar = getattr(self, 'cbar', None)
        if (art is None or ax is None or art.axes is not ax or cbar is None
                or getattr(art, 'get_array', None) is None
                or art.get_array().shape[:2] != image.shape[:2]
                or getattr(self, '_drawn_cbar_label', None) != getattr(self, '_cbar_label', None)
                or getattr(self, 'red_rect', None) is None or self.red_rect.axes is not ax):
            return False
        try:
            art.set_data(image)
            if art.get_cmap().name != getattr(cmap, 'name', cmap):
                art.set_cmap(cmap)
            art.set_clim(vmin, vmax)
            cbar.update_normal(art)
            if getattr(self, 'spaxel_info_text', None) is not None:
                self.spaxel_info_text.set_text(self._map_readout().rstrip('\n'))
        except Exception as e:
            print(f'In-place cube update failed ({type(e).__name__}: {e}); redrawing fully.')
            return False
        self._cube_bg = None             # the hover blit background is stale
        self._refresh_cube_hud()
        self.canvas.draw_idle()
        return True





    def redraw_current_image(self):
        """Re-render the currently-displayed field (white-light or a map) using
        the last draw_image arguments. Used after the spatial mask changes."""
        if getattr(self, '_last_data', None) is None:
            return
        self.draw_image(self._last_data,
                        cmap=getattr(self, '_last_cmap', 'gray'),
                        scale=getattr(self, '_last_scale', 'linear'),
                        from_fits=getattr(self, '_last_from_fits', False))

    def show_mask_preview(self, keep_field):
        """Outline the kept region as a contour on the cube image (mirrors the
        SNR-mask contour). keep_field is a 2D array, 1 where kept, 0 elsewhere."""
        self.clear_mask_preview()
        if keep_field is None or getattr(self, 'ax', None) is None:
            return
        keep_field = self._cube_view_2d(keep_field)
        try:
            self._mask_preview_cs = self.ax.contour(
                keep_field, levels=[0.5], colors='#4fc3f7', linewidths=1.5)
            self.canvas.draw_idle()
        except Exception as e:
            print(f"Mask preview contour failed: {type(e).__name__}: {e}")

    def show_sky_region_preview(self, keep_field):
        """Preview a self-sky region: outline what is KEPT, hatch what is NOT.

        keep_field is 1.0 where the spaxel contributes to the sky, 0.0 where it
        is excluded, NaN off-detector.

        The hatch marks the EXCLUDED spaxels — the galaxy and whatever else the
        vetoes removed — because that is the thing the user is deciding about.
        An outline alone leaves "which side is in?" ambiguous on a mask with
        several disconnected pieces, which is exactly the shape a stacked veto
        produces.
        """
        self.clear_mask_preview()
        if keep_field is None or getattr(self, 'ax', None) is None:
            return
        field = self._cube_view_2d(np.asarray(keep_field, dtype=float))
        try:
            # hatch.linewidth is consulted at DRAW time, not at creation, so it
            # cannot be set-and-restored around the call; it is set once here.
            # Nothing else in this app hatches.
            plt.rcParams['hatch.linewidth'] = 0.6

            excluded = np.where(np.isfinite(field), 1.0 - field, np.nan)
            self._mask_excl_cs = self.ax.contourf(
                excluded, levels=[0.5, 1.5], colors='none', hatches=['/////'])
            # contourf draws filled polygons; we want only the hatch strokes.
            try:
                colls = self._mask_excl_cs.collections     # matplotlib < 3.8
            except AttributeError:
                colls = [self._mask_excl_cs]
            for coll in colls:
                coll.set_facecolor('none')
                coll.set_edgecolor('#d32f2f')
                # linewidth 0 suppresses the HATCH as well, not just the polygon
                # outline — the Agg renderer paints the hatch as part of the edge
                # stroke, so a zero-width edge draws nothing at all. Keep it thin
                # and let the thin boundary stand; hatch.linewidth above controls
                # the hatch strokes themselves.
                coll.set_linewidth(0.5)

            # Keep the cyan boundary as well: the hatch says which side is out,
            # the contour says exactly where the edge is.
            self._mask_preview_cs = self.ax.contour(
                field, levels=[0.5], colors='#4fc3f7', linewidths=1.2)
            self.canvas.draw_idle()
        except Exception as e:
            print(f"Sky-region preview failed: {type(e).__name__}: {e}")

    def clear_mask_preview(self):
        """Remove any mask-preview contour drawn by show_mask_preview."""
        excl = getattr(self, '_mask_excl_cs', None)
        if excl is not None:
            try:
                excl.remove()
            except Exception:
                try:
                    for coll in excl.collections:
                        coll.remove()
                except Exception:
                    pass
            self._mask_excl_cs = None
        cs = getattr(self, '_mask_preview_cs', None)
        if cs is not None:
            try:
                cs.remove()  # matplotlib ≥3.8: ContourSet is itself an Artist
            except Exception:
                try:
                    for coll in cs.collections:  # older matplotlib
                        coll.remove()
                except Exception:
                    pass
            self._mask_preview_cs = None
            try:
                self.canvas.draw_idle()
            except Exception:
                pass

    def get_spectrum_at_spaxel(self, x, y):
        """Fetch the 1D spectrum corresponding to the given spaxel (x, y)."""
        x = int(np.clip(x, 0, FITS_DATA.shape[2] - 1))
        y = int(np.clip(y, 0, FITS_DATA.shape[1] - 1))
        spectrum = FITS_DATA[:, y, x]
        return spectrum


    def finalize_line(self):
        """Finalize the drawn line when the 'd' key is pressed again."""
        if self.drawing_line and self.line_start is not None:
            # Get the final position of the cursor in the spectrum plot
            end_x, end_y = self.spectrum_cursor_pos
            self.current_line.set_xdata([self.line_start[0], end_x])
            self.current_line.set_ydata([self.line_start[1], end_y])
            
            # Redraw the canvas to reflect the final line
            self.spectrum_canvas.draw()
    
    def update_line(self, x1, x2):
        """Update the line in the plot while keeping y1 and y2 fixed."""
        if hasattr(self, 'current_line') and hasattr(self, 'line_start') and hasattr(self, 'spectrum_cursor_pos'):
            y1 = self.line_start[1]  # Keep the original y1
            y2 = self.spectrum_cursor_pos[1]  # Keep the original y2
            
            # Recalculate the slope and intercept to maintain (y1, y2)
            if x1 != x2:  # Avoid division by zero
                self.slope = (y2 - y1) / (x2 - x1)
                self.intercept = y1 - self.slope * x1
            else:
                print("Warning: x1 and x2 are the same. Vertical line assumed.")
                self.slope = float('inf')  # Indicates a vertical line
                self.intercept = None  # Not defined for vertical lines
    
            self.current_line.set_data([x1, x2], [y1, y2])  # Update with new x1, x2
            self.spectrum_canvas.draw()  # Refresh the plot
            # print(f"Updated line: x1={x1}, y1={y1}, x2={x2}, y2={y2}, slope={self.slope}, intercept={self.intercept}")

    
    def update_line_with_slope_intercept(self, x1, x2, slope, intercept):
        """Update the line in the plot based on the updated slope and intercept."""
        if hasattr(self, 'current_line'):
            y1 = slope * x1 + intercept
            y2 = slope * x2 + intercept
            print(y1,y2)
            self.current_line.set_data([x1, x2], [y1, y2])
            self.spectrum_canvas.draw()  # Refresh the plot
            print(f"Redrawing line with updated slope={slope} and intercept={intercept}")
        
        # Store the slope and intercept for future updates
        self.slope = slope
        self.intercept = intercept






    def _show_fit_dock(self):
        """Open the Workbench (if collapsed) with Fit Parameters in front."""
        self._expand_workbench()
        wb = getattr(self, 'workbench', None)
        if wb is not None:
            wb.show_pinned()

    def _expand_workbench(self):
        """Ensure the Workbench is initialized and visible in the right-column L-split."""
        if self.fit_params_dock is None:
            self._init_fit_params_dock()
        if not self.fit_params_dock.isVisible():
            self.fit_params_dock.show()
            rh = max(400, self.right_splitter.height() or self.height())
            self.right_splitter.setSizes([int(rh * 0.54), int(rh * 0.46)])
            self.open_fit_params_button.setText("▼  Workbench · Fit Parameters")

    def _prompt_manual_stretch(self):
        """Prompt for custom vmin/vmax clip limits and activate 'manual' stretch."""
        if getattr(self, '_last_data', None) is None:
            return
        cur_lo = float(getattr(self, '_manual_vmin', 0.0))
        cur_hi = float(getattr(self, '_manual_vmax', 1.0))
        dlg = QDialog(self)
        dlg.setWindowTitle('Manual Stretch Limits')
        form = QFormLayout(dlg)
        lo_edit = QLineEdit(f'{cur_lo:.6g}')
        hi_edit = QLineEdit(f'{cur_hi:.6g}')
        form.addRow('Minimum (vmin):', lo_edit)
        form.addRow('Maximum (vmax):', hi_edit)
        brow = QHBoxLayout()
        ok_b = QPushButton('Apply'); ok_b.setDefault(True)
        cancel_b = QPushButton('Cancel')
        brow.addWidget(ok_b); brow.addWidget(cancel_b)
        form.addRow(brow)

        def _apply():
            try:
                self._manual_vmin = float(lo_edit.text().strip())
                self._manual_vmax = float(hi_edit.text().strip())
            except ValueError:
                return
            self.stretch_combo.blockSignals(True)
            self.stretch_combo.setCurrentText('manual')
            self.stretch_combo.blockSignals(False)
            self._cube_redraw_with_current_settings()
            dlg.accept()

        ok_b.clicked.connect(_apply)
        lo_edit.returnPressed.connect(_apply)
        hi_edit.returnPressed.connect(_apply)
        cancel_b.clicked.connect(dlg.reject)
        dlg.exec_()

    def _attach_cube_display_submenus(self, parent_menu):
        """Attach radio-synced Cube Zoom, Image Stretch, Image Scale, and Colormap
        submenus to `parent_menu` (shared by the top View menu and cube right-click)."""
        # 1) Cube Zoom
        zoom_sub = parent_menu.addMenu("Cube Zoom")
        zin = QAction("Zoom In", self); zin.setMenuRole(QAction.NoRole)
        zin.triggered.connect(self._cube_zoom_in)
        zout = QAction("Zoom Out", self); zout.setMenuRole(QAction.NoRole)
        zout.triggered.connect(self._cube_zoom_out)
        zoom_sub.addAction(zin)
        zoom_sub.addAction(zout)
        zoom_sub.addSeparator()
        zoom_actions = {}
        for idx in range(self.zoom_combo.count()):
            lbl = self.zoom_combo.itemText(idx)
            if lbl == "3.125%":
                zoom_sub.addSeparator()
            za = QAction(lbl, self)
            za.setMenuRole(QAction.NoRole)
            za.setCheckable(True)
            za.triggered.connect(lambda _c=False, t=lbl: self.zoom_combo.setCurrentText(t))
            zoom_sub.addAction(za)
            zoom_actions[lbl] = za
        zoom_sub.aboutToShow.connect(
            lambda: [a.setChecked(k == self.zoom_combo.currentText()) for k, a in zoom_actions.items()])

        # 2) Image Stretch
        stretch_sub = parent_menu.addMenu("Image Stretch")
        stretch_actions = {}
        for idx in range(self.stretch_combo.count()):
            lbl = self.stretch_combo.itemText(idx)
            if lbl == "manual":
                stretch_sub.addSeparator()
                sa = QAction("Manual Limits (vmin, vmax)…", self)
                sa.setMenuRole(QAction.NoRole)
                sa.setCheckable(True)
                sa.triggered.connect(lambda _c=False: self._prompt_manual_stretch())
            else:
                sa = QAction(lbl, self)
                sa.setMenuRole(QAction.NoRole)
                sa.setCheckable(True)
                sa.triggered.connect(lambda _c=False, t=lbl: self.stretch_combo.setCurrentText(t))
            stretch_sub.addAction(sa)
            stretch_actions[lbl] = sa
        stretch_sub.aboutToShow.connect(
            lambda: [a.setChecked(k == self.stretch_combo.currentText()) for k, a in stretch_actions.items()])

        # 3) Image Scale
        scale_sub = parent_menu.addMenu("Image Scale")
        scale_actions = {}
        for idx in range(self.scale_combo.count()):
            lbl = self.scale_combo.itemText(idx)
            sca = QAction(lbl, self)
            sca.setMenuRole(QAction.NoRole)
            sca.setCheckable(True)
            sca.triggered.connect(lambda _c=False, t=lbl: self.scale_combo.setCurrentText(t))
            scale_sub.addAction(sca)
            scale_actions[lbl] = sca
        scale_sub.aboutToShow.connect(
            lambda: [a.setChecked(k == self.scale_combo.currentText()) for k, a in scale_actions.items()])

        # 4) Colormap
        cmap_sub = parent_menu.addMenu("Colormap")
        cmap_actions = {}
        for idx in range(self.cube_cmap_combo.count()):
            lbl = self.cube_cmap_combo.itemText(idx)
            ca = QAction(lbl, self)
            ca.setMenuRole(QAction.NoRole)
            ca.setCheckable(True)
            ca.triggered.connect(lambda _c=False, t=lbl: self.cube_cmap_combo.setCurrentText(t))
            cmap_sub.addAction(ca)
            cmap_actions[lbl] = ca
        cmap_sub.aboutToShow.connect(
            lambda: [a.setChecked(k == self.cube_cmap_combo.currentText()) for k, a in cmap_actions.items()])

    def _on_cube_context_menu(self, event):
        """Show cube display & overlay context menu on right-click in the cube canvas."""
        if event.button != 3:
            return
        menu = QMenu(self)
        self._attach_cube_display_submenus(menu)

        is_cube = FITS_DATA is not None and not getattr(self, 'is_1d_spectrum', False)
        orient_sub = menu.addMenu("Orientation & Axes")
        for _lbl, _fn in (("Rotate 90° Clockwise",        lambda: self._cube_rotate(90)),
                          ("Rotate 90° Counter-Clockwise", lambda: self._cube_rotate(-90)),
                          ("Flip Horizontal",             lambda: self._cube_flip('h')),
                          ("Flip Vertical",               lambda: self._cube_flip('v'))):
            oa = orient_sub.addAction(_lbl)
            oa.setEnabled(is_cube)
            oa.triggered.connect(_fn)
        orient_sub.addSeparator()
        ra_act = orient_sub.addAction("Show RA/Dec Coordinates")
        ra_act.setCheckable(True)
        ra_act.setEnabled(is_cube)
        ra_act.setChecked(getattr(self, '_cube_coords_mode', 'xy') == 'radec')
        ra_act.triggered.connect(lambda _c=False: self._cube_toggle_coords())

        menu.addSeparator()
        fp = self.fit_params_window
        if fp is not None:
            qa_sub = menu.addMenu("Quality Maps")
            for _qlabel, _qcol, _qcmap, _qcenter in fp.QUALITY_MAPS:
                qa = qa_sub.addAction(_qlabel)
                qa.triggered.connect(
                    lambda _c=False, c=_qcol, m=_qcmap, z=_qcenter, lb=_qlabel:
                    fp.show_quality_map(c, cmap=m, center_zero=z, label=lb))
            wl_act = menu.addAction("Show White-Light Cube Image")
            wl_act.setEnabled(FITS_DATA is not None)
            wl_act.triggered.connect(self._show_white_light_image)
            msk_act = menu.addAction("Mask Spaxels…")
            msk_act.setEnabled(is_cube)
            msk_act.triggered.connect(fp.mask_spaxels)

        bkg_act = menu.addAction("Background Image & WCS Alignment…")
        bkg_act.setEnabled(hasattr(self, 'bkg_image_btn') and self.bkg_image_btn.isEnabled())
        bkg_act.triggered.connect(self._show_bkg_image_dialog)

        menu.addSeparator()
        rst_act = menu.addAction("Reset Cube View")
        rst_act.setEnabled(FITS_DATA is not None)
        rst_act.triggered.connect(self._cube_reset_view)

        pos = (self.canvas.mapToGlobal(event.guiEvent.pos())
               if getattr(event, 'guiEvent', None) is not None else QCursor.pos())
        menu.exec_(pos)

    def _show_white_light_image(self):
        """Return the cube viewer from any parameter/quality map to the white-light cube."""
        if FITS_DATA is None or getattr(FITS_DATA, 'ndim', 0) != 3:
            return   # no cube to collapse (a 1-D spectrum, or nothing loaded)
        self._map_refresher = None
        self._cbar_label = ''
        cmap = self.cube_cmap_combo.currentText() if hasattr(self, 'cube_cmap_combo') else 'gray'
        self.draw_image(FITS_DATA, cmap=cmap, scale='linear', from_fits=True)

    def _show_shortcuts_dialog(self):
        QMessageBox.information(
            self, 'HyperCube Keyboard & Mouse Shortcuts',
            '<b>Cube Map Canvas</b><br>'
            '• <b>Hover / Click</b>: preview spaxel spectrum / lock &amp; unlock spaxel<br>'
            '• <b>Left-drag</b>: adjust image brightness &amp; contrast<br>'
            '• <b>Scroll wheel</b>: zoom cube in / out<br><br>'
            '<b>Spectrum Canvas</b><br>'
            '• <b>Hold C + drag</b>: live channel-map wavelength window<br>'
            '• <b>Hold X / V + drag</b>: continuum sideband windows for channel-map subtraction<br>'
            '• <b>D</b> (two clicks/drag): draw linear continuum region<br>'
            '• <b>S</b> (click knots, Enter): draw spline continuum region<br>'
            '• <b>P</b> (two clicks): draw Chebyshev polynomial continuum region<br>'
            '• <b>G</b>: place / adjust Gaussian emission-line component<br>'
            '• <b>Right-click</b>: reset spectrum zoom')

    def _show_about_dialog(self):
        QMessageBox.about(
            self, 'About HyperCube',
            f'<b>HyperCube v{__version__}</b><br><br>'
            'Interactive &amp; batch per-spaxel emission-line and stellar-continuum '
            'fitting for IFU spectroscopy (KCWI, MUSE, JWST).<br><br>'
            'Kader et al. (2025, 2026)')

    def create_menu_bar_VisualizerWindow(self):
        """Build the native top-of-screen menu bar for HyperCube."""
        menu_bar = QMenuBar(self)
        # Keep native macOS screen-top menu bar enabled on darwin.
        fp = self.fit_params_window

        def _act(menu, text, slot=None, shortcut=None, checkable=False, role=QAction.NoRole):
            a = QAction(text, self)
            a.setMenuRole(role)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            if checkable:
                a.setCheckable(True)
            if slot is not None:
                a.triggered.connect(slot)
            menu.addAction(a)
            return a

        # ── 1. File ──────────────────────────────────────────────────────────
        file_menu = menu_bar.addMenu("File")
        self._menus = {'File': file_menu}
        _act(file_menu, "Open FITS Cube…", self.open_fits_file, "Ctrl+O")
        _act(file_menu, "Load Session…", self.load_session, "Ctrl+Shift+O")
        _act(file_menu, "Save Session…", self.save_session, "Ctrl+S")
        file_menu.addSeparator()

        def _load_fit_and_show():
            fp.load_cube_fit()
            if isinstance(df_fit, pd.DataFrame) and len(df_fit) > 0:
                self._show_fit_dock()

        _act(file_menu, "Load Cube Fit (CSV)…", _load_fit_and_show)
        self._act_save_fit_csv  = _act(file_menu, "Save Cube Fit (CSV)…", fp.save_cube_fit, "Ctrl+E")
        self._act_save_fit_fits = _act(file_menu, "Save Cube Fit (FITS Maps)…", fp.save_fit_result_fitsfile)
        file_menu.addSeparator()

        def _load_tpl_and_show():
            fp.load_template()
            if len(df_cont) > 0:
                self._show_fit_dock()

        _act(file_menu, "Load Rest-Frame Template…", _load_tpl_and_show)
        self._act_save_template = _act(file_menu, "Save Rest-Frame Template…", fp.save_template)
        file_menu.addSeparator()
        self._act_quit = _act(file_menu, "Quit HyperCube", self.close, "Ctrl+Q", role=QAction.QuitRole)
        # Actions that need a cube fit (local extensions may add to it).
        self._fit_actions = [self._act_save_fit_csv, self._act_save_fit_fits]

        def _sync_file_menu():
            has_fit = isinstance(globals().get('df_fit'), pd.DataFrame) and len(df_fit) > 0
            has_model = isinstance(globals().get('df_cont'), pd.DataFrame) and len(df_cont) > 0
            for act in self._fit_actions:
                act.setEnabled(has_fit)
            self._act_save_template.setEnabled(has_model)
        file_menu.aboutToShow.connect(_sync_file_menu)
        _sync_file_menu()

        # ── 2. Cube ──────────────────────────────────────────────────────────
        cube_menu = menu_bar.addMenu("Cube")
        self._menus['Cube'] = cube_menu
        _act(cube_menu, "Target Metadata (Source, z, R)…", fp._show_source_dialog)
        self._act_meas_errors = _act(cube_menu, "Measurement Errors (1σ)…", fp.open_measurement_errors_dialog)
        self._act_selfsky     = _act(cube_menu, "Self-Sky Subtraction…", fp.open_selfsky_dialog)
        cube_menu.addSeparator()
        self._act_bkg_overlay = _act(cube_menu, "Background Image & WCS Alignment…", self._show_bkg_image_dialog)
        cube_menu.addSeparator()
        self._act_wl_scale   = _act(cube_menu, "Wavelength Scale Factor (λ)…", self.press_scaleWL_button)
        self._act_flux_scale = _act(cube_menu, "Flux Scale Factor (F)…", self.press_scaleflux_button)

        def _sync_cube_menu():
            loaded = FITS_DATA is not None
            is_cube = loaded and not getattr(self, 'is_1d_spectrum', False)
            self._act_meas_errors.setEnabled(is_cube)
            self._act_selfsky.setEnabled(is_cube)
            self._act_wl_scale.setEnabled(loaded)
            self._act_flux_scale.setEnabled(loaded)
            self._act_bkg_overlay.setEnabled(
                hasattr(self, 'bkg_image_btn') and self.bkg_image_btn.isEnabled())
        cube_menu.aboutToShow.connect(_sync_cube_menu)
        _sync_cube_menu()

        # ── 3. Model ─────────────────────────────────────────────────────────
        model_menu = menu_bar.addMenu("Model")
        self._menus['Model'] = model_menu

        def _add_blank_region():
            self._show_fit_dock()
            fp._on_add_region_button_click()

        def _add_stellar_region():
            self._show_fit_dock()
            fp.open_stellar_templates()

        self._act_add_region = _act(model_menu, "Add Blank Spectral Region", _add_blank_region, "Ctrl+Shift+R")
        self._act_stellar_tpl = _act(model_menu, "Fit Stellar Continuum (pPXF)…", _add_stellar_region)
        self._act_smart_constraints = _act(model_menu, "Smart Constraints…", fp.open_smart_constraints_dialog)
        model_menu.addSeparator()
        _act(model_menu, "Load Rest-Frame Template…", _load_tpl_and_show)
        self._act_save_template_m = _act(model_menu, "Save Rest-Frame Template…", fp.save_template)
        model_menu.addSeparator()
        _act(model_menu, "Load Initial Guesses (CSV)…", lambda: [fp.open_file(), self._show_fit_dock()])
        _act(model_menu, "Save Initial Guesses (CSV)…", fp.save_file)

        def _sync_model_menu():
            ed = fp._edit_mode()
            has_model = isinstance(globals().get('df_cont'), pd.DataFrame) and len(df_cont) > 0
            self._act_add_region.setEnabled(not ed)
            self._act_smart_constraints.setEnabled(not ed and len(df) > 0)
            self._act_save_template_m.setEnabled(has_model)
        model_menu.aboutToShow.connect(_sync_model_menu)

        # ── 4. Fit ───────────────────────────────────────────────────────────
        fit_menu = menu_bar.addMenu("Fit")
        self._menus['Fit'] = fit_menu
        _act(fit_menu, "Fit Current Spaxel", fp.fit_single_spaxel, "Ctrl+Return")
        self._act_edit_spaxel   = _act(fit_menu, "Edit / Clear Current Spaxel Fit…", fp.clear_spaxel_fit)
        self._act_cancel_edit   = _act(fit_menu, "Cancel Spaxel Edit", fp.cancel_spaxel_edit)
        fit_menu.addSeparator()
        _act(fit_menu, "Fit Entire Cube", fp.fit_cube, "Ctrl+Shift+Return")
        fit_menu.addSeparator()

        self._act_seq_fit = _act(
            fit_menu, "Sequential Core → Outflow",
            lambda checked: fp.sequential_fit_checkbox.setChecked(bool(checked)),
            checkable=True)
        self._act_vseed_fit = _act(
            fit_menu, "Velocity-Seeded Centroids (V-seed)",
            lambda checked: fp.velocity_seed_checkbox.setChecked(bool(checked)),
            checkable=True)
        self._act_cik_prior = _act(
            fit_menu, "CiK Context Prior",
            lambda checked: fp.cik_prior_checkbox.setChecked(bool(checked)),
            checkable=True)

        def _prompt_cik_lambda():
            val, ok = QInputDialog.getDouble(
                self, 'CiK Prior Weight (λ)',
                'Prior weight λ (fit minimizes χ² − 2λ·ln p(M|C)):',
                fp.cik_lambda_spin.value(), 0.0, 100.0, 2)
            if ok:
                fp.cik_lambda_spin.setValue(val)

        def _prompt_worker_cores():
            ncpu = max(1, os.cpu_count() or 2)
            val, ok = QInputDialog.getInt(
                self, 'Parallel Worker Cores',
                f'Worker processes for Fit Cube (1 = serial, max {ncpu}):',
                fp._fit_worker_count(), 1, ncpu, 1)
            if ok:
                fp._cores_spin.setValue(val)

        self._act_cik_lambda = _act(fit_menu, "CiK Prior Weight (λ)…", _prompt_cik_lambda)
        self._act_cores      = _act(fit_menu, "Parallel Worker Cores…", _prompt_worker_cores)
        fit_menu.addSeparator()

        # Post-fit tools live here per user preference
        self._act_rectify = _act(fit_menu, "Rectify Bad Fits…", fp.fix_fits)
        self._act_nbavg   = _act(fit_menu, "Neighbour Average…", fp.open_neighbor_average_dialog)
        fit_menu.addSeparator()
        self._act_clear_all = _act(fit_menu, "Clear All Cube Fits…", fp.clear_all_fits)

        def _sync_fit_menu():
            has_fit = isinstance(globals().get('df_fit'), pd.DataFrame) and len(df_fit) > 0
            ed = fp._edit_mode()
            self._act_cancel_edit.setEnabled(ed)
            self._act_edit_spaxel.setEnabled(self.current_spaxel is not None and not ed)
            self._act_seq_fit.blockSignals(True)
            self._act_seq_fit.setChecked(fp.sequential_fit_checkbox.isChecked())
            self._act_seq_fit.blockSignals(False)
            self._act_vseed_fit.blockSignals(True)
            self._act_vseed_fit.setChecked(fp.velocity_seed_checkbox.isChecked())
            self._act_vseed_fit.blockSignals(False)
            fp._refresh_cik_prior_control()
            self._act_cik_prior.setEnabled(fp.cik_prior_checkbox.isEnabled())
            self._act_cik_prior.blockSignals(True)
            self._act_cik_prior.setChecked(fp.cik_prior_checkbox.isChecked())
            self._act_cik_prior.blockSignals(False)
            self._act_cik_lambda.setEnabled(fp.cik_lambda_spin.isEnabled())
            self._act_cik_lambda.setText(f"CiK Prior Weight (λ = {fp.cik_lambda_spin.value():.2f})…")
            self._act_cores.setText(f"Parallel Worker Cores ({fp._fit_worker_count()})…")
            self._act_rectify.setEnabled(has_fit)
            self._act_nbavg.setEnabled(has_fit)
            self._act_clear_all.setEnabled(has_fit or bool(spaxel_overrides))
        fit_menu.aboutToShow.connect(_sync_fit_menu)

        # ── 5. Maps ──────────────────────────────────────────────────────────
        maps_menu = menu_bar.addMenu("Maps")
        self._menus['Maps'] = maps_menu
        self._act_white_light = _act(maps_menu, "Show White-Light Cube Image", self._show_white_light_image)
        _act(maps_menu, "Mask Spaxels (Map / S/N Gate)…", fp.mask_spaxels, "Ctrl+M")
        maps_menu.addSeparator()

        qa_sub = maps_menu.addMenu("Quality Maps")
        for _qlabel, _qcol, _qcmap, _qcenter in fp.QUALITY_MAPS:
            _qa = QAction(_qlabel, self)
            _qa.setMenuRole(QAction.NoRole)
            _qa.triggered.connect(
                lambda _checked=False, c=_qcol, m=_qcmap, z=_qcenter, lb=_qlabel:
                fp.show_quality_map(c, cmap=m, center_zero=z, label=lb))
            qa_sub.addAction(_qa)

        line_maps_sub = maps_menu.addMenu("Fitted Parameter Maps")

        def _populate_line_maps():
            line_maps_sub.clear()
            has_fit = isinstance(globals().get('df_fit'), pd.DataFrame) and len(df_fit) > 0
            if not has_fit and (not isinstance(df_stellar, pd.DataFrame) or len(df_stellar) == 0):
                empty = QAction("(No cube fit loaded)", self)
                empty.setEnabled(False)
                line_maps_sub.addAction(empty)
                return
            if has_fit and isinstance(df, pd.DataFrame) and len(df) > 0:
                for _, lrow in df.iterrows():
                    try:
                        lid = int(np.int64(lrow['Line_ID']))
                        rid = int(np.int64(lrow['region_ID']))
                        lname = str(lrow['Line_Name'])
                    except Exception:
                        continue
                    lsub = line_maps_sub.addMenu(f"{lname}  (Region {rid + 1})")
                    for _plbl, _pkey in (('Amplitude', 'Amp_fit'),
                                         (f'Centroid [{wave_label()}]', 'Centroid_fit'),
                                         ('Velocity [km/s]', 'v_fit'),
                                         ('Dispersion σ [km/s]', 'Sigma_fit')):
                        pa = QAction(_plbl, self)
                        pa.setMenuRole(QAction.NoRole)
                        pa.triggered.connect(
                            lambda _c=False, r=rid, k=f"{lid}~{_pkey}":
                            fp.on_fit_button_click(r, k))
                        lsub.addAction(pa)
            if isinstance(df_stellar, pd.DataFrame) and len(df_stellar) > 0 and 'cont_type' in df_cont.columns:
                sregs = df_cont[df_cont['cont_type'] == 'stellar']
                if len(sregs) > 0:
                    line_maps_sub.addSeparator()
                    for _, srow in sregs.iterrows():
                        srid = int(np.int64(srow['region_ID']))
                        sname = str(srow.get('Continuum Name', f'Region {srid + 1}'))
                        va = QAction(f"Stellar V [km/s] — {sname}", self)
                        va.setMenuRole(QAction.NoRole)
                        va.triggered.connect(lambda _c=False, r=srid: fp._stellar_map('stellar_V', r))
                        sa = QAction(f"Stellar σ [km/s] — {sname}", self)
                        sa.setMenuRole(QAction.NoRole)
                        sa.triggered.connect(lambda _c=False, r=srid: fp._stellar_map('stellar_sigma', r))
                        line_maps_sub.addAction(va)
                        line_maps_sub.addAction(sa)

        line_maps_sub.aboutToShow.connect(_populate_line_maps)

        maps_menu.addSeparator()
        self._act_snr_contour = _act(
            maps_menu, "Show S/N Gate Contour",
            self.set_snr_contour_visible, checkable=True)
        self._act_edited_overlay = _act(
            maps_menu, "Highlight Edited Spaxels",
            lambda _checked: self.toggle_edited_overlay(), checkable=True)
        self._act_prior_overlay = _act(
            maps_menu, "Highlight CiK Prior-Applied Spaxels",
            lambda _checked: self.toggle_prior_overlay(), checkable=True)

        def _sync_maps_menu():
            self._act_white_light.setEnabled(FITS_DATA is not None)
            self._act_snr_contour.blockSignals(True)
            self._act_snr_contour.setChecked(bool(getattr(self, '_show_snr_contour', False)))
            self._act_snr_contour.blockSignals(False)
            self._act_edited_overlay.blockSignals(True)
            self._act_edited_overlay.setChecked(bool(getattr(self, '_edited_overlay_on', False)))
            self._act_edited_overlay.blockSignals(False)
            self._act_prior_overlay.blockSignals(True)
            self._act_prior_overlay.setChecked(bool(getattr(self, '_prior_overlay_on', False)))
            self._act_prior_overlay.blockSignals(False)
        maps_menu.aboutToShow.connect(_sync_maps_menu)

        # ── 6. View ──────────────────────────────────────────────────────────
        view_menu = menu_bar.addMenu("View")
        self._menus['View'] = view_menu
        self._act_show_fit_dock = _act(
            view_menu, "Show Workbench (Fit Parameters)",
            lambda _checked: self.toggle_fit_params_dock(), "Ctrl+J", checkable=True)
        self._act_show_bounds = _act(
            view_menu, "Show Parameter Bounds Columns",
            fp.set_show_param_bounds, "Ctrl+B", checkable=True)
        self._act_show_residuals = _act(
            view_menu, "Show Spectrum Residuals Strip",
            self.set_residuals_visible, checkable=True)
        self._act_show_residuals.setChecked(True)
        self._act_snr_contour_view = _act(
            view_menu, "Show S/N Gate Contour",
            self.set_snr_contour_visible, checkable=True)
        view_menu.addSeparator()

        self._attach_cube_display_submenus(view_menu)

        orient_menu = view_menu.addMenu("Orientation & Axes")
        self._xform_actions = [
            _act(orient_menu, "Rotate 90° Clockwise",        lambda: self._cube_rotate(90)),
            _act(orient_menu, "Rotate 90° Counter-Clockwise", lambda: self._cube_rotate(-90)),
            _act(orient_menu, "Flip Horizontal",             lambda: self._cube_flip('h')),
            _act(orient_menu, "Flip Vertical",               lambda: self._cube_flip('v')),
        ]
        for _xa in self._xform_actions:
            _xa.setEnabled(bool(getattr(self, '_data_loaded', False)))
        orient_menu.addSeparator()
        self._act_radec_coords = _act(
            orient_menu, "Show RA/Dec Coordinates",
            lambda _checked: self._cube_toggle_coords(), checkable=True)

        view_menu.addSeparator()
        _act(view_menu, "Reset Panel Layout", self._reset_panel_layout)
        _act(view_menu, "Reset Cube View", self._cube_reset_view)
        _act(view_menu, "Reset Spectrum Zoom",
             lambda: self.reset_zoom() if getattr(self, 'spectrum_ax', None) is not None else None)
        view_menu.addSeparator()
        add_ui_scale_menu(self, view_menu)

        def _sync_view_menu():
            vis = self.fit_params_dock is not None and self.fit_params_dock.isVisible()
            self._act_show_fit_dock.blockSignals(True)
            self._act_show_fit_dock.setChecked(vis)
            self._act_show_fit_dock.blockSignals(False)
            self._act_show_bounds.blockSignals(True)
            self._act_show_bounds.setChecked(bool(getattr(fp, '_show_param_bounds', False)))
            self._act_show_bounds.blockSignals(False)
            self._act_show_residuals.blockSignals(True)
            self._act_show_residuals.setChecked(bool(getattr(self, '_show_residuals', True)))
            self._act_show_residuals.blockSignals(False)
            self._act_snr_contour_view.blockSignals(True)
            self._act_snr_contour_view.setChecked(bool(getattr(self, '_show_snr_contour', False)))
            self._act_snr_contour_view.blockSignals(False)
            is_cube = FITS_DATA is not None and not getattr(self, 'is_1d_spectrum', False)
            for _xa in self._xform_actions:
                _xa.setEnabled(is_cube)
            self._act_radec_coords.setEnabled(is_cube)
            self._act_radec_coords.blockSignals(True)
            self._act_radec_coords.setChecked(getattr(self, '_cube_coords_mode', 'xy') == 'radec')
            self._act_radec_coords.blockSignals(False)
        view_menu.aboutToShow.connect(_sync_view_menu)

        # ── 7. Support (the Support Astronomer: AI agents via MCP) ────────────
        support_menu = menu_bar.addMenu("Support")
        self._menus['Support'] = support_menu
        _act(support_menu, "Support Astronomer (experimental)…", self._show_support_panel)
        _act(support_menu, "Agent Log", self._show_agent_log)
        _act(support_menu, "Agent Server…", self._show_agent_server_dialog)

        # ── 8. Help ──────────────────────────────────────────────────────────
        help_menu = menu_bar.addMenu("Help")
        self._menus['Help'] = help_menu
        _act(help_menu, "Keyboard & Mouse Shortcuts…", self._show_shortcuts_dialog)
        _act(help_menu, "About HyperCube", self._show_about_dialog, role=QAction.AboutRole)

        self._load_local_extensions()
        return menu_bar

    # ── Support Astronomer: the MCP server agents connect to ─────────────────
    def start_agent_server(self):
        """Start (once) the loopback MCP server agent CLIs drive HyperCube through;
        returns the transport. See HyperCube_Agent_SPEC.md."""
        tr = getattr(self, '_agent_transport', None)
        if tr is not None and tr.running:
            return tr
        import HyperCube_AgentTools as hctools
        self._agent_invoker = _GuiInvoker(self)
        server = hcagent.McpServer(version=__version__, instructions=hctools.INSTRUCTIONS,
                                   call_on_gui=self._agent_invoker)
        hctools.register(server, self)
        tr = hcagent.HttpTransport(server)
        tr.start()
        hcagent.write_connection_file(tr.url, tr.token)
        self._agent_server, self._agent_transport = server, tr
        try:                                   # Stage 4: banner, log, pause, watch speed
            import HyperCube_AgentWatch as hcwatch
            if getattr(self, '_agent_watch', None) is None:
                self._agent_watch = hcwatch.AgentWatch(self)
            self._agent_watch.attach(server)
        except Exception as e:
            print(f'Agent watch layer not available: {e}')
        print(f'Agent server: {tr.url} ({len(server.tools)} tools)')
        return tr

    def _show_support_panel(self):
        """The Support tab (Workbench): launcher for the user's agent CLI over a
        real terminal, connected to this HyperCube (HyperCube_Agent_SPEC.md §3)."""
        if self.tool_host.bring_front('support'):
            return
        try:
            import HyperCube_Terminal as hcterm
        except ImportError as e:              # no pty/termios (Windows)
            QMessageBox.information(
                self, 'Support Astronomer',
                'The Support terminal needs a POSIX system (macOS or Linux): '
                f'{e}.\n\nAgents can still connect from your own terminal: '
                'Support → Agent Server…')
            return

        def run_bg(fn, on_done):
            task = _BackgroundTask(fn, self)
            tasks = self.__dict__.setdefault('_support_tasks', set())
            tasks.add(task)
            task.done.connect(on_done)
            task.failed.connect(lambda m: on_done(None))
            task.finished.connect(lambda t=task: (tasks.discard(t), t.deleteLater()))
            task.start()
        panel = hcterm.SupportPanel(self, run_bg=run_bg)
        self._support_panel = panel
        self.tool_host.adopt('support', panel, 'Support')

    def _show_agent_log(self):
        """Every agent step, with Undo / Export / Replay (starts the server: replay
        runs through the same tools)."""
        self.start_agent_server()
        self._agent_watch.open_log()

    def stop_agent_server(self):
        tr = getattr(self, '_agent_transport', None)
        if tr is None:
            return
        w = getattr(self, '_agent_watch', None)
        if w is not None:
            try:
                w.detach()                     # releases a paused call first
            except RuntimeError:
                pass
        try:
            tr.stop()
        finally:
            hcagent.remove_connection_file()
            self._agent_transport = None
            print('Agent server stopped.')

    def _show_agent_server_dialog(self):
        """Start/stop the agent server and show how to connect an agent CLI from
        any terminal (route A; the Support tab, Stage 3, will launch it in-app)."""
        dlg = QDialog(self)
        dlg.setWindowTitle('Agent Server (Support Astronomer — experimental)')
        dlg.setMinimumWidth(ui_px(620))
        lay = QVBoxLayout(dlg)
        intro = QLabel('Lets an AI agent you have installed (Claude Code, Codex, …) see and, in '
                       'later builds, drive this HyperCube window through MCP. The server listens '
                       'on this computer only and needs the session token below. This build\'s '
                       'tools are read-only.')
        intro.setWordWrap(True)
        lay.addWidget(intro)
        status = QLabel()
        status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(status)
        cmds = QtWidgets.QPlainTextEdit()
        cmds.setReadOnly(True)
        cmds.setMinimumHeight(ui_px(150))
        lay.addWidget(cmds)
        row = QHBoxLayout()
        start_btn, copy_btn, close_btn = QPushButton(), QPushButton('Copy'), QPushButton('Close')
        row.addWidget(start_btn)
        row.addStretch(1)
        row.addWidget(copy_btn)
        row.addWidget(close_btn)
        lay.addLayout(row)

        def refresh():
            tr = getattr(self, '_agent_transport', None)
            if tr is not None and tr.running:
                n = len(self._agent_server.tools)
                clients = ', '.join(f"{c['name']} {c['version']}" for c in self._agent_server.clients[-3:])
                status.setText(f'<b>Running</b> at {tr.url} — {n} tools'
                               + (f'<br>Connected: {clients}' if clients else ''))
                start_btn.setText('Stop server')
                cmds.setPlainText(
                    '# Claude Code, in any terminal:\n'
                    + hcagent.shell_line(hcagent.claude_command(tr.url, tr.token)) + '\n\n'
                    + '# Codex:\n'
                    + f'export {hcagent.TOKEN_ENV}={tr.token}\n'
                    + hcagent.shell_line(hcagent.codex_command(tr.url)) + '\n\n'
                    + '# stdio-only clients (e.g. Claude Desktop): command "python3", args\n'
                    + f'#   ["{Path(__file__).with_name("hypercube_mcp_bridge.py")}"]\n')
            else:
                status.setText('<b>Stopped.</b>')
                start_btn.setText('Start server')
                cmds.setPlainText('')
            copy_btn.setEnabled(bool(cmds.toPlainText()))

        def toggle():
            tr = getattr(self, '_agent_transport', None)
            if tr is not None and tr.running:
                self.stop_agent_server()
            else:
                try:
                    self.start_agent_server()
                except Exception as e:
                    QMessageBox.warning(dlg, 'Agent server', f'Could not start: {e}')
            refresh()
        start_btn.clicked.connect(toggle)
        copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(cmds.toPlainText()))
        close_btn.clicked.connect(dlg.accept)
        refresh()
        dlg.exec_()

    def add_menu_action(self, menu, text, slot, needs_fit=False):
        """Add an action to a top menu ('File', 'Cube', 'Fit', …) — for local
        extensions. In File it goes above Quit; `needs_fit` keeps it disabled
        until a cube fit exists."""
        act = QAction(text, self)
        act.triggered.connect(lambda _checked=False: slot())
        if menu == 'File':
            self._menus[menu].insertAction(self._act_quit, act)
        else:
            self._menus[menu].addAction(act)
        if needs_fit:
            self._fit_actions.append(act)
            act.setEnabled(isinstance(globals().get('df_fit'), pd.DataFrame) and len(df_fit) > 0)
        return act

    def _load_local_extensions(self):
        """Optional site-specific additions: if a module `HyperCube_local` can be
        imported, its `extend(viewer)` is called once the menus exist. It is not
        part of HyperCube, and a failure in it never stops HyperCube starting."""
        try:
            import HyperCube_local
        except ModuleNotFoundError as e:
            if e.name != 'HyperCube_local':
                print(f'HyperCube_local not loaded: {e}')
            return
        except Exception as e:
            print(f'HyperCube_local not loaded: {e!r}')
            return
        try:
            HyperCube_local.extend(self)
        except Exception as e:
            print(f'HyperCube_local.extend failed: {e!r}')

    def _init_fit_params_dock(self):
        """Create FitParamsWindow and place it in the bottom half of the right-column L-split."""
        if self.fit_params_dock is not None:
            return
        self.fit_params_window = FitParamsWindow(
            viewer_window=self, df=df, df_cont=df_cont, current_line=''
        )
        self.fit_params_dock = _FitDockPanel(self.right_splitter)
        # The Workbench: Fit Parameters is its pinned first tab; tools join it
        # as further tabs (HyperCube_Workbench_SPEC.md).
        self.workbench = hcwb.Workbench(self.fit_params_dock)
        self.workbench.set_pinned(self.fit_params_window.centralWidget(), 'Fit Parameters')
        self.fit_params_dock.setWidget(self.workbench)
        # Tools dock here as tabs; `tool_host` is the one place they open,
        # float, dock back and close.
        self.tool_host = hcwb.ToolHost(self, self.workbench, self._expand_workbench)
        self._workbench_status_timer = QTimer(self)
        self._workbench_status_timer.timeout.connect(self._refresh_workbench_status)
        self._workbench_status_timer.start(1000)
        self.fit_params_dock.visibilityChanged.connect(self._on_dock_visibility_changed)
        self.right_splitter.addWidget(self.fit_params_dock)
        self.right_splitter.setStretchFactor(0, 3)
        self.right_splitter.setStretchFactor(1, 2)
        self.fit_params_dock.hide()
        self.open_fit_params_button.setText("▲  Workbench · Fit Parameters")

    def _ensure_fit_params_open_and_add_region(self):
        """Called after each interactive continuum draw (D/S/P keys).

        Guarantees the Fit Parameters dock is visible and appends the newly
        created spectral region card.
        """
        new_id = len(df_cont) - 1  # index of the region just added
        if self.fit_params_dock is None:
            self._init_fit_params_dock()
        self._show_fit_dock()   # drawing a region always lands on Fit Parameters
        self.fit_params_window.add_spectral_frame(
            f"Spectral Region {new_id + 1}", df_cont, df, ID=new_id, addframe=False
        )

    def _refresh_workbench_status(self):
        """Pinned tab label carries status: 'Fit Parameters — 3 regions · fitted'."""
        wb = getattr(self, 'workbench', None)
        if wb is None:
            return
        n = len(df_cont) if isinstance(globals().get('df_cont'), pd.DataFrame) else 0
        fitted = isinstance(globals().get('df_fit'), pd.DataFrame) and len(df_fit) > 0
        parts = []
        if n:
            parts.append(f"{n} region{'s' if n != 1 else ''}")
        if fitted:
            parts.append('fitted')
        wb.set_pinned_title('Fit Parameters' + (' — ' + ' · '.join(parts) if parts else ''))

    def toggle_fit_params_dock(self):
        """⌘J / the status-bar button: open the Workbench on Fit Parameters, or
        collapse it. With another tab in front, the first press brings Fit
        Parameters forward rather than collapsing."""
        if self.fit_params_dock is None:
            self._init_fit_params_dock()
        wb = getattr(self, 'workbench', None)
        if self.fit_params_dock.isVisible() and wb is not None and not wb.pinned_is_current():
            wb.show_pinned()
            return
        if self.fit_params_dock.isVisible():
            self.fit_params_dock.hide()
            self.open_fit_params_button.setText("▲  Workbench · Fit Parameters")
        else:
            self._show_fit_dock()

    def _on_dock_visibility_changed(self, visible):
        """Keep the toggle button label and View menu checkmark in sync."""
        if visible:
            self.open_fit_params_button.setText("▼  Workbench · Fit Parameters")
        else:
            self.open_fit_params_button.setText("▲  Workbench · Fit Parameters")
        act = getattr(self, '_act_show_fit_dock', None)
        if act is not None:
            act.blockSignals(True)
            act.setChecked(bool(visible))
            act.blockSignals(False)

    def open_fit_params_window(self):
        """Opens the FitParamsWindow when the button is clicked.
        
        Kept for backwards-compatibility (e.g. calls from other code paths).
        Delegates to the dock toggle so behaviour is consistent.
        """
        self.toggle_fit_params_dock()

    def closeEvent(self, event):
        """Override closeEvent to ensure the console is still active after closing the window"""
        sp = getattr(self, '_support_panel', None)
        if sp is not None:
            try:
                sp.shutdown()                  # end the terminal's shell / agent
            except RuntimeError:
                pass
        self.stop_agent_server()
        app = QApplication.instance()
        if app:
            app.quit()  # Quit the QApplication when the window is closed
        event.accept()  # Accept the event and close the window
        

class FitParamsWindow(QtWidgets.QMainWindow):
    buttons_dict = {}

    def __init__(self, viewer_window, df_cont, df, current_line):
        super().__init__()
        self.viewer_window = viewer_window
        df_cont = df_cont
        df = df
        self.fitloaded = False
        self._sequential_fit = False   # sequential core→outflow fit mode (off by default)
        self._velocity_seed_fit = False  # per-spaxel velocity-seeded cube fits (off by default)
        self._last_velocity_seeds = None  # hcvs.SeedResult of the last seeded cube fit
        self._show_param_bounds = False   # collapse the 6 min/max bound columns by default
        self._collapsed_regions = set()   # region_IDs currently collapsed as 1-line accordions
        self._active_inline_editor = None
        self.current_line = current_line
        self.setWindowTitle("Fit Parameters")
        self.buttons_dict = {}

        # Share target metadata pills (Source, z, R) placed on ViewerWindow's bar
        self.source_name_button     = viewer_window.source_name_button
        self.source_redshift_button = viewer_window.source_redshift_button
        self.resolving_power_button = viewer_window.resolving_power_button
        self.source_name_button.clicked.connect(
            lambda: self.on_button_click(data_frame=df_obs, frame_id=0, button_name='sourcename'))
        self.source_redshift_button.clicked.connect(
            lambda: self.on_button_click(data_frame=df_obs, frame_id=0, button_name='redshift'))
        self.resolving_power_button.clicked.connect(
            lambda: self.on_button_click(data_frame=df_obs, frame_id=0, button_name='resolvingpower'))
        self.sync_obs_buttons()

        self.main_widget = QWidget()
        self.setCentralWidget(self.main_widget)
        layout = QVBoxLayout(self.main_widget)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # ── Pinned single-row Fit Action Strip (never scrolls out of view) ──
        self.fit_action_bar = self._create_pinned_fit_bar()
        layout.addWidget(self.fit_action_bar)

        # Scroll Area (holds Spectral Region cards only)
        self.scroll_area = QScrollArea(self.main_widget)
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        layout.addWidget(self.scroll_area, 1)

        # ── Fit-progress bar (cube fit, Rectify, stellar cube fit) ──────────
        # Shown along the bottom of the MAIN window, not inside this panel: the
        # Workbench may be collapsed, scrolled or showing another tab while a
        # long fit runs. `fit_progress_frame` is the strip itself, so every
        # setVisible / isVisible call shows and hides the whole strip.
        _pframe = QFrame()
        _pframe.setObjectName('fit_progress_frame')
        _pf = QHBoxLayout(_pframe)
        _pf.setContentsMargins(8, 3, 8, 3)
        _pf.setSpacing(8)
        self.fit_progress_label = QLabel('')
        self.fit_progress_label.setStyleSheet('font-weight: bold;')
        self.fit_progress_bar = QProgressBar()
        self.fit_progress_bar.setTextVisible(True)
        self.fit_progress_bar.setFixedHeight(ui_px(18))
        self.fit_cancel_button = QPushButton('Cancel')
        self.fit_cancel_button.setFixedHeight(ui_px(20))
        self.fit_cancel_button.setToolTip('Stop the in-progress cube fit')
        self.fit_cancel_button.clicked.connect(self._cancel_running_fit)
        _pf.addWidget(self.fit_progress_label)
        _pf.addWidget(self.fit_progress_bar, 1)
        _pf.addWidget(self.fit_cancel_button)
        self.fit_progress_frame = QtWidgets.QToolBar('Fit progress', viewer_window)
        self.fit_progress_frame.setObjectName('FitProgressStrip')
        self.fit_progress_frame.setMovable(False)
        self.fit_progress_frame.setFloatable(False)
        self.fit_progress_frame.setStyleSheet(
            'QToolBar#FitProgressStrip { background:#14171f; border-top:1px solid #252b38;'
            ' padding:1px; spacing:0; }')
        _pframe.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        self.fit_progress_frame.addWidget(_pframe)
        try:
            viewer_window.addToolBarBreak(Qt.BottomToolBarArea)        # its own row
            viewer_window.addToolBar(Qt.BottomToolBarArea, self.fit_progress_frame)
        except Exception:
            layout.addWidget(self.fit_progress_frame)     # no main window: keep it here
        self.fit_progress_frame.setVisible(False)
        self._fit_cancelled = False

        # Container for spectral region cards inside the scroll area
        self.scroll_container = QWidget()
        self.outer_scroll_layout = QVBoxLayout(self.scroll_container)
        self.outer_scroll_layout.setSpacing(8)
        self.outer_scroll_layout.setContentsMargins(2, 2, 2, 2)
        self.scroll_layout = self.outer_scroll_layout
        self.scroll_container.setLayout(self.outer_scroll_layout)
        self.scroll_container.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        self.scroll_area.setWidget(self.scroll_container)

        self._refresh_fit_action_bar()

        if len(df_cont) == 0:
            self.spectral_count = 0
        else:
            self.spectral_count = 1
            self.add_spectral_frame("Spectral Region 1", df_cont, df, ID=0, addframe=False)

        self.setGeometry(100, 100, 1200, 400)
        # Note: visibility is managed by the QDockWidget in ViewerWindow.

    def _add_spline_continuum_buttons(self, regionID, grid_layout):
        """Compact panel display for a spline continuum region: name, type,
        x-range, knot count, and an Edit-knots button."""
        reg = df_cont.loc[df_cont['region_ID'] == regionID]
        if len(reg) == 0:
            return
        r = reg.iloc[0]
        kx = _as_float_list(r['knots_x'])
        name = str(r['Continuum Name'])

        labels = ['Continuum Name', 'Type', 'x1', 'x2', '# Knots', '']
        for c, lbl in enumerate(labels):
            grid_layout.addWidget(QLabel(lbl), 0, c)

        name_btn = FrameButton(name, 0, 0, regionID, 'continuum~Continuum Name', cell_role='input')
        name_btn.clicked.connect(partial(self.on_button_click, data_frame=df_cont,
                                         frame_id=regionID, button_name='continuum~Continuum Name'))
        grid_layout.addWidget(name_btn, 1, 0)
        self.buttons_dict[(regionID, 'continuum~Continuum Name')] = name_btn

        type_btn = FrameButton('spline', 0, 1, regionID, 'continuum~cont_type', cell_role='readonly')
        type_btn.setDisabled(True)
        grid_layout.addWidget(type_btn, 1, 1)

        x1_btn = FrameButton(_fmt(min(kx)) if kx else '—', 0, 2, regionID, 'continuum~x1', cell_role='readonly')
        x1_btn.setDisabled(True)
        grid_layout.addWidget(x1_btn, 1, 2)
        self.buttons_dict[(regionID, 'continuum~x1')] = x1_btn

        x2_btn = FrameButton(_fmt(max(kx)) if kx else '—', 0, 3, regionID, 'continuum~x2', cell_role='readonly')
        x2_btn.setDisabled(True)
        grid_layout.addWidget(x2_btn, 1, 3)
        self.buttons_dict[(regionID, 'continuum~x2')] = x2_btn

        nk_btn = FrameButton(str(len(kx)), 0, 4, regionID, 'continuum~nknots', cell_role='readonly')
        nk_btn.setDisabled(True)
        grid_layout.addWidget(nk_btn, 1, 4)
        self.buttons_dict[(regionID, 'continuum~nknots')] = nk_btn

        edit_btn = QPushButton('Edit knots…')
        edit_btn.clicked.connect(partial(self._edit_spline_knots, regionID))
        grid_layout.addWidget(edit_btn, 1, 5)

    def _add_poly_continuum_buttons(self, regionID, grid_layout):
        """Compact panel display for a polynomial (Chebyshev) continuum region."""
        reg = df_cont.loc[df_cont['region_ID'] == regionID]
        if len(reg) == 0:
            return
        r = reg.iloc[0]
        deg = r['poly_degree']
        deg_txt = str(int(deg)) if pd.notna(deg) else '—'

        labels = ['Continuum Name', 'Type', 'x1', 'x2', 'Degree', '']
        for c, lbl in enumerate(labels):
            grid_layout.addWidget(QLabel(lbl), 0, c)

        name_btn = FrameButton(str(r['Continuum Name']), 0, 0, regionID, 'continuum~Continuum Name', cell_role='input')
        name_btn.clicked.connect(partial(self.on_button_click, data_frame=df_cont,
                                         frame_id=regionID, button_name='continuum~Continuum Name'))
        grid_layout.addWidget(name_btn, 1, 0)
        self.buttons_dict[(regionID, 'continuum~Continuum Name')] = name_btn

        for c, (txt, key) in enumerate([
                ('poly', 'continuum~cont_type'),
                (_fmt(r['x1']), 'continuum~x1'),
                (_fmt(r['x2']), 'continuum~x2'),
                (deg_txt, 'continuum~poly_degree')], start=1):
            b = FrameButton(txt, 0, c, regionID, key, cell_role='readonly')
            b.setDisabled(True)
            grid_layout.addWidget(b, 1, c)
            self.buttons_dict[(regionID, key)] = b

        edit_btn = QPushButton('Edit degree…')
        edit_btn.clicked.connect(partial(self._edit_poly_degree, regionID))
        grid_layout.addWidget(edit_btn, 1, 5)

    def _add_stellar_continuum_buttons(self, regionID, grid_layout):
        """Compact panel for a stellar (pPXF) continuum region."""
        reg = df_cont.loc[df_cont['region_ID'] == regionID]
        if len(reg) == 0:
            return
        r = reg.iloc[0]
        moments = int(r['stellar_moments']) if pd.notna(r.get('stellar_moments')) else 2
        lib = str(r.get('stellar_library', '') or '')

        cells = [('Name', 'continuum~Continuum Name', str(r['Continuum Name']), True),
                 ('Type', 'continuum~cont_type', 'stellar', False),
                 ('Library', 'continuum~stellar_library', lib, False),
                 ('V (km/s)', 'stellar~stellar_V_0', _fmt(r.get('stellar_V_0')), True),
                 ('σ (km/s)', 'stellar~stellar_sigma_0', _fmt(r.get('stellar_sigma_0')), True),
                 ('scale', 'stellar~stellar_scale_0', _fmt(r.get('stellar_scale_0')), True)]
        if moments >= 4:
            cells += [('h3', 'stellar~stellar_h3_0', _fmt(r.get('stellar_h3_0')), True),
                      ('h4', 'stellar~stellar_h4_0', _fmt(r.get('stellar_h4_0')), True)]

        for c, (lbl, key, txt, editable) in enumerate(cells):
            grid_layout.addWidget(QLabel(lbl), 0, c)
            b = FrameButton(txt, 0, c, regionID, key, cell_role=('input' if editable else 'readonly'))
            if editable:
                b.clicked.connect(partial(self.on_button_click, data_frame=df_cont,
                                          frame_id=regionID, button_name=key))
            else:
                b.setDisabled(True)
            grid_layout.addWidget(b, 1, c)
            self.buttons_dict[(regionID, key)] = b

        ncol = len(cells)
        grid_layout.addWidget(QLabel(''), 0, ncol)
        refit = QPushButton('Refit Stellar')
        refit.setToolTip('Re-run pPXF for the current spaxel')
        refit.clicked.connect(partial(self._refit_stellar_region, regionID))
        grid_layout.addWidget(refit, 1, ncol)

        grid_layout.addWidget(QLabel(''), 0, ncol + 1)
        fitcube = QPushButton('Fit Stellar (Cube)')
        fitcube.setToolTip('Run pPXF on every SNR-gated spaxel → stellar V/σ maps')
        fitcube.clicked.connect(self.fit_stellar_cube)
        grid_layout.addWidget(fitcube, 1, ncol + 1)

        cur_V, cur_sig = self._current_stellar_kin(regionID)
        grid_layout.addWidget(QLabel('V map'), 0, ncol + 2)
        vmap = QPushButton(_fmt(cur_V))
        vmap.setProperty("cellRole", "map")
        vmap.setCursor(Qt.PointingHandCursor)
        vmap.setToolTip('Show this region\'s stellar velocity map (current spaxel value shown)')
        vmap.clicked.connect(partial(self._stellar_map, 'stellar_V', regionID))
        grid_layout.addWidget(vmap, 1, ncol + 2)
        self.buttons_dict[(regionID, 'stellar~vmap')] = vmap
        grid_layout.addWidget(QLabel('σ map'), 0, ncol + 3)
        smap = QPushButton(_fmt(cur_sig))
        smap.setProperty("cellRole", "map")
        smap.setCursor(Qt.PointingHandCursor)
        smap.setToolTip('Show this region\'s stellar dispersion map (current spaxel value shown)')
        smap.clicked.connect(partial(self._stellar_map, 'stellar_sigma', regionID))
        grid_layout.addWidget(smap, 1, ncol + 3)
        self.buttons_dict[(regionID, 'stellar~smap')] = smap

    def _edit_poly_degree(self, regionID):
        """Dialog to change a polynomial region's degree; re-seeds the Chebyshev
        coefficients by re-fitting the displayed spectrum over the region range."""
        global df_cont
        reg = df_cont.loc[df_cont['region_ID'] == regionID]
        if len(reg) == 0:
            return
        idx = reg.index[0]
        x1 = float(reg.iloc[0]['x1']); x2 = float(reg.iloc[0]['x2'])
        cur_deg = int(reg.iloc[0]['poly_degree']) if pd.notna(reg.iloc[0]['poly_degree']) else 3

        sl = getattr(self.viewer_window, 'spectrum_line', None)
        npts = 0
        if sl is not None:
            xx = np.asarray(sl.get_xdata(), float); yy = np.asarray(sl.get_ydata(), float)
            npts = int(np.count_nonzero((xx >= x1) & (xx <= x2) & np.isfinite(yy)))
        max_deg = max(1, min(7, npts - 1)) if npts >= 2 else 7

        dlg = QDialog(self)
        dlg.setWindowTitle(f'Polynomial degree — region {regionID + 1}')
        v = QVBoxLayout(dlg)
        v.addWidget(QLabel(f'Range {x1:.2f} – {x2:.2f}   ({npts} pixels)'))
        rowl = QHBoxLayout(); rowl.addWidget(QLabel('Chebyshev degree:'))
        spin = QtWidgets.QSpinBox(); spin.setRange(1, max_deg); spin.setValue(min(cur_deg, max_deg))
        rowl.addWidget(spin); rowl.addStretch(); v.addLayout(rowl)
        okrow = QHBoxLayout(); apply_btn = QPushButton('Apply'); cancel_btn = QPushButton('Cancel')
        okrow.addStretch(); okrow.addWidget(cancel_btn); okrow.addWidget(apply_btn); v.addLayout(okrow)
        cancel_btn.clicked.connect(dlg.reject)

        def _apply():
            deg = int(spin.value())
            if sl is None:
                dlg.reject(); return
            xx = np.asarray(sl.get_xdata(), float); yy = np.asarray(sl.get_ydata(), float)
            mm = (xx >= x1) & (xx <= x2) & np.isfinite(yy)
            if np.count_nonzero(mm) < deg + 1:
                QMessageBox.warning(dlg, 'Degree', 'Not enough points in range for this degree.')
                return
            try:
                cheb = np.polynomial.Chebyshev.fit(xx[mm], yy[mm], deg, domain=[x1, x2])
                coefs = [float(c) for c in cheb.coef]
            except Exception as e:
                QMessageBox.warning(dlg, 'Degree', f'Fit failed: {e}')
                return
            df_cont.at[idx, 'poly_degree'] = deg
            df_cont.at[idx, 'poly_coef_0'] = coefs
            df_cont.at[idx, 'poly_coef_fit'] = []   # stale until next fit
            self.viewer_window._redraw_poly_region(regionID)
            if (regionID, 'continuum~poly_degree') in self.buttons_dict:
                self.buttons_dict[(regionID, 'continuum~poly_degree')].setText(str(deg))
            dlg.accept()
        apply_btn.clicked.connect(_apply)
        dlg.exec_()

    def _edit_spline_knots(self, regionID):
        """Dialog to view/edit the (x, y) knots of a spline continuum region."""
        global df_cont
        reg = df_cont.loc[df_cont['region_ID'] == regionID]
        if len(reg) == 0:
            return
        idx = reg.index[0]
        kx = _as_float_list(reg.iloc[0]['knots_x'])
        ky = _as_float_list(reg.iloc[0]['knots_y_0'])

        dlg = QDialog(self)
        dlg.setWindowTitle(f'Edit spline knots — region {regionID + 1}')
        dlg.setMinimumWidth(ui_px(320))
        v = QVBoxLayout(dlg)
        v.addWidget(QLabel('Knot positions (wavelength x, flux y). '
                           'Initial guess for the fit.'))

        table = QtWidgets.QTableWidget(len(kx), 2)
        table.setHorizontalHeaderLabels(['x (wavelength)', 'y (flux)'])
        table.horizontalHeader().setStretchLastSection(True)
        for i, (xv, yv) in enumerate(zip(kx, ky)):
            table.setItem(i, 0, QtWidgets.QTableWidgetItem(repr(round(xv, 4))))
            table.setItem(i, 1, QtWidgets.QTableWidgetItem(repr(yv)))
        v.addWidget(table)

        btn_row = QHBoxLayout()
        add_btn = QPushButton('+ Knot'); rm_btn = QPushButton('− Selected')
        btn_row.addWidget(add_btn); btn_row.addWidget(rm_btn); btn_row.addStretch()
        v.addLayout(btn_row)

        def _add_row():
            r = table.rowCount(); table.insertRow(r)
            table.setItem(r, 0, QtWidgets.QTableWidgetItem('0'))
            table.setItem(r, 1, QtWidgets.QTableWidgetItem('0'))
        def _rm_row():
            r = table.currentRow()
            if r >= 0:
                table.removeRow(r)
        add_btn.clicked.connect(_add_row)
        rm_btn.clicked.connect(_rm_row)

        ok_row = QHBoxLayout()
        apply_btn = QPushButton('Apply'); cancel_btn = QPushButton('Cancel')
        ok_row.addStretch(); ok_row.addWidget(cancel_btn); ok_row.addWidget(apply_btn)
        v.addLayout(ok_row)
        cancel_btn.clicked.connect(dlg.reject)

        def _apply():
            nkx, nky = [], []
            for r in range(table.rowCount()):
                try:
                    xv = float(table.item(r, 0).text())
                    yv = float(table.item(r, 1).text())
                except (TypeError, ValueError):
                    continue
                nkx.append(xv); nky.append(yv)
            if len(nkx) < 2:
                QMessageBox.warning(dlg, 'Edit knots', 'A spline needs at least 2 valid knots.')
                return
            order = np.argsort(nkx)
            nkx = [round(float(nkx[i]), 4) for i in order]
            nky = [float(nky[i]) for i in order]
            df_cont.at[idx, 'knots_x'] = nkx
            df_cont.at[idx, 'knots_y_0'] = nky
            df_cont.at[idx, 'x1'] = nkx[0]
            df_cont.at[idx, 'x2'] = nkx[-1]
            # Refresh the on-plot spline and the panel display cells
            self.viewer_window._redraw_spline_region(regionID)
            b = self.buttons_dict
            if (regionID, 'continuum~x1') in b: b[(regionID, 'continuum~x1')].setText(_fmt(nkx[0]))
            if (regionID, 'continuum~x2') in b: b[(regionID, 'continuum~x2')].setText(_fmt(nkx[-1]))
            if (regionID, 'continuum~nknots') in b: b[(regionID, 'continuum~nknots')].setText(str(len(nkx)))
            dlg.accept()
        apply_btn.clicked.connect(_apply)
        dlg.exec_()

    @staticmethod
    def _spread_grid_row(grid_layout, row, n_cols, spans=None, last_narrow=True):
        """Spread one populated grid row across `n_cols` columns.

        A spectral region's continuum row shares one QGridLayout with its line
        rows, which are `n_cols` wide and carry equal stretch on every column.
        A continuum row has a third as many cells, so at one column each it was
        squeezed into the left ~40% of the frame while the line rows spread
        across all of it. Spanning the spare columns puts the two on one width.

        The last cell is the narrow 'x' delete button and stays at a single
        column instead of stretching to match its neighbours. Returns the spans
        used, so the header row can be given the button row's layout and keep
        each label over the cell it names.
        """
        widgets, seen = [], set()
        for c in range(grid_layout.columnCount()):
            item = grid_layout.itemAtPosition(row, c)
            w = item.widget() if item is not None else None
            if w is not None and id(w) not in seen:
                seen.add(id(w))
                widgets.append(w)
        if not widgets:
            return spans
        if spans is None:
            n = len(widgets)
            tail = 1 if (last_narrow and n > 1) else 0
            free, cells = n_cols - tail, n - tail
            if cells < 1 or free < cells:
                return None          # already at least as wide as the grid
            base, extra = divmod(free, cells)
            # The leftmost cells hold the longest text (the region name, the
            # parameter labels), so the remainder goes to them.
            spans = [base + (1 if i < extra else 0) for i in range(cells)]
            spans += [1] * tail
        col = 0
        for w, span in zip(widgets, spans):
            grid_layout.removeWidget(w)
            grid_layout.addWidget(w, row, col, 1, span)
            col += span
        return spans

    def add_continuum_buttons(self, regionID, grid_layout):
        # Spline regions get a dedicated, compact display (type, x-range, knot
        # count, Edit knots…). Linear regions use the original column grid.
        _reg = df_cont.loc[df_cont['region_ID'] == regionID]
        _rtype = str(_reg.iloc[0]['cont_type']) if (len(_reg) > 0 and 'cont_type' in df_cont.columns) else 'linear'
        if _rtype == 'spline':
            self._add_spline_continuum_buttons(regionID, grid_layout)
            return
        if _rtype == 'poly':
            self._add_poly_continuum_buttons(regionID, grid_layout)
            return
        if _rtype == 'stellar':
            self._add_stellar_continuum_buttons(regionID, grid_layout)
            return

        # Columns not rendered as buttons here (region_ID/lineactor and the
        # spline/poly-only columns, which never appear for linear regions).
        _hidden_cont_cols = {'region_ID', 'lineactor',
                             'cont_type', 'knots_x', 'knots_y_0', 'knots_y_fit',
                             'poly_degree', 'poly_coef_0', 'poly_coef_fit'}
        # Stellar-only columns (present once any region is stellar) are not
        # parameters of a linear region; shown, they cost the card ~200 px.
        _hidden_cont_cols |= {c for c in df_cont.columns if str(c).startswith('stellar_')}
        # Add Labels (continuum button labels)
        for col, col_name in enumerate(df_cont.columns):
            if col_name not in _hidden_cont_cols:
                label = QLabel(col_name)
                # May shrink (clipped, full name in the tooltip): at full text
                # width these headers set the card's minimum, and once that
                # exceeds the panel Qt squeezes every column — the line names too.
                label.setToolTip(str(col_name))
                label.setMinimumWidth(1)
                label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
                # label.setStyleSheet("""
                #     font-family: "Segoe UI";
                #     font-size: 12pt;
                #     border: none;
                #     padding-right: 10px;
                #     padding-left: 10px;
                #     padding-top: 5px;
                #     padding-bottom: 5px;
                #     background-color: snow;
                #     color: black;
                #     font: bold;
                #     width: 64px;
                # """)
                grid_layout.addWidget(label, 0, col)
            
        # Add Data (continuum buttons)
        _rid_col = df_cont.columns.get_loc('region_ID')  # look up by name, not a fixed index
        for row in range(df_cont.shape[0]):
           for col, col_name in enumerate(df_cont.columns):
               if col_name not in _hidden_cont_cols:
                   if np.int64(df_cont.iloc[row, _rid_col]) == np.int64(regionID):
                       button_name = 'continuum~'+col_name
                       # button_text = str(df_cont.iloc[row, col]) if 'fit' not in col_name.lower() else ''
                       if (col_name == 'Continuum Name') or (type(df_cont.iloc[row, col]) == str):
                             button_text = str(df_cont.iloc[row, col]) if 'fit' not in col_name.lower() else ''
                       else:
                             button_text = _fmt(df_cont.iloc[row, col]) if 'fit' not in col_name.lower() else ''
                       button = FrameButton(button_text, row, col, regionID, button_name)
                       # button.setStyleSheet("""
                       #     font-family: "Segoe UI";
                       #     font-size: 10pt;
                       #     border: 2px solid;
                       #     border-color: steelblue;
                       #     border-radius: 5px;
                       #     padding-right: 10px;
                       #     padding-left: 10px;
                       #     padding-top: 5px;
                       #     padding-bottom: 5px;
                       #     background-color: lightskyblue;
                       #     highlight-color; cyan;
                       #     color: k;
                       #     font: bold;
                       #     width: 64px;
                       # """)
                       
                       if col >= 5:
                           button.set_cell_role('readonly')
                           button.setDisabled(True)
                       else:
                           button.set_cell_role('input')
                           button.setToolTip(f'Click to edit {col_name} inline (Tab / Enter)')
                           button.clicked.connect(partial(self.on_button_click, data_frame=df_cont, frame_id=regionID, button_name=button_name))

                       grid_layout.addWidget(button, 1, col)
                       self.buttons_dict[(regionID, button_name)] = button

    def _visible_line_columns(self):
        """Return (header_labels, df_col_names) for spectral line rows.

        By default, the 6 min/max bound columns are collapsed so each region card
        shows 9 spacious columns + delete; bounds remain directly editable inside
        each parameter's click dialog or can be expanded via View -> Show Parameter
        Bounds Columns (or the Bounds toggle on the Fit bar).
        """
        if getattr(self, '_show_param_bounds', False):
            headers = [
                'Line Name',
                '<i>&lambda;</i><sub>rest</sub>',
                '<i>f</i><sub>&lambda;,0</sub>',
                '<i>f</i><sub>&lambda;,0,min</sub>',
                '<i>f</i><sub>&lambda;,0,max</sub>',
                '<i>&lambda;</i><sub>obs,0</sub>',
                '<i>&lambda;</i><sub>obs,0,min</sub>',
                '<i>&lambda;</i><sub>obs,0,max</sub>',
                '&sigma;<sub>0</sub> [km/s]',
                '&sigma;<sub>0,min</sub> [km/s]',
                '&sigma;<sub>0,max</sub> [km/s]',
                '<i>f</i><sub>&lambda;,fit</sub>',
                '<i>&lambda;</i><sub>obs,fit</sub>',
                'v<sub>fit</sub>',
                '&sigma;<sub>fit</sub> [km/s]',
            ]
            cols = [
                'Line_Name', 'Rest Wavelength',
                'Amp_0', 'Amp_0_lowlim', 'Amp_0_highlim',
                'Centroid_0', 'Centroid_0_lowlim', 'Centroid_0_highlim',
                'Sigma_0', 'Sigma_0_lowlim', 'Sigma_0_highlim',
                'Amp_fit', 'Centroid_fit', 'v_fit', 'Sigma_fit',
            ]
        else:
            headers = [
                'Line Name',
                '<i>&lambda;</i><sub>rest</sub>',
                '<i>f</i><sub>&lambda;,0</sub>',
                '<i>&lambda;</i><sub>obs,0</sub>',
                '&sigma;<sub>0</sub> [km/s]',
                '<i>f</i><sub>&lambda;,fit</sub>',
                '<i>&lambda;</i><sub>obs,fit</sub>',
                'v<sub>fit</sub>',
                '&sigma;<sub>fit</sub> [km/s]',
            ]
            cols = [
                'Line_Name', 'Rest Wavelength',
                'Amp_0', 'Centroid_0', 'Sigma_0',
                'Amp_fit', 'Centroid_fit', 'v_fit', 'Sigma_fit',
            ]
        return headers, cols

    @staticmethod
    def _format_sigma_bound_kms(raw_val, cen0):
        try:
            v = float(raw_val)
        except (TypeError, ValueError):
            return ''
        if np.isnan(v):
            return ''
        if np.isinf(v):
            return '-inf' if v < 0 else 'inf'
        return _fmt_param(sigma_wl_to_kms(v, cen0), 'Sigma_0_lowlim')

    def _style_line_param_button(self, button, row_series, col_name):
        """Set tooltip (and a subtle border cue when bounds columns are collapsed)
        on Amp_0 / Centroid_0 / Sigma_0 buttons so active bounds remain visible."""
        if col_name not in ('Amp_0', 'Centroid_0', 'Sigma_0'):
            return
        lo_col, hi_col = f'{col_name}_lowlim', f'{col_name}_highlim'
        lo_raw = _safe_float(row_series.get(lo_col, np.nan))
        hi_raw = _safe_float(row_series.get(hi_col, np.nan))
        if col_name == 'Sigma_0':
            cen0 = row_series.get('Centroid_0', np.nan)
            lo_str = self._format_sigma_bound_kms(lo_raw, cen0) or '0'
            hi_str = self._format_sigma_bound_kms(hi_raw, cen0) or 'inf'
            unit = ' km/s'
        else:
            lo_str = _fmt_param(lo_raw, lo_col) or ('-inf' if col_name == 'Centroid_0' else '0')
            hi_str = _fmt_param(hi_raw, hi_col) or 'inf'
            unit = f' {wave_label()}' if col_name == 'Centroid_0' else ''

        if col_name == 'Centroid_0':
            has_custom = (not np.isnan(lo_raw) and np.isfinite(lo_raw)) or (not np.isnan(hi_raw) and np.isfinite(hi_raw))
        else:
            has_custom = ((not np.isnan(lo_raw) and np.isfinite(lo_raw) and lo_raw != 0.0)
                          or (not np.isnan(hi_raw) and np.isfinite(hi_raw)))

        val_txt = self._line_button_text(row_series, col_name)
        button.setToolTip(
            f"{col_name}: {val_txt}{unit}\n"
            f"Bounds: [{lo_str}, {hi_str}]{unit}\n"
            "Click to edit inline (Tab / Enter)  ·  Right-click to edit bounds")
        if has_custom and not getattr(self, '_show_param_bounds', False):
            button.set_cell_role("inputBounded")
        else:
            button.set_cell_role("input")
        button.setStyleSheet("")

    def _format_line_name_face(self, row_series):
        """Return (face_text, tooltip_text) for a Line_Name cell including K-group & tie badges."""
        lname = str(row_series.get('Line_Name', ''))
        kg = self._kgroup_of(lname)
        badges = []
        tip_lines = [f"Line: {lname}", "Click to edit name, constraints & kinematic group"]
        if kg:
            ref = self._kgroup_reference(kg)
            if ref == lname:
                badges.append(f"{kg}★")
                tip_lines.append(f"Kinematic group: {kg} (reference anchor)")
            else:
                badges.append(kg)
                tip_lines.append(f"Kinematic group: {kg}" + (f" (tied to {ref})" if ref else ""))
        cval = row_series.get('constraints', None)
        has_expr = False
        if isinstance(cval, str) and cval.strip() not in ('', "['', '', '', '', '']", '[]', 'nan'):
            try:
                parsed = ast.literal_eval(cval)
                if isinstance(parsed, list):
                    non_kg = [s.strip() for s in parsed if s and s.strip() and not s.strip().startswith(('cen ==', 'sigma =='))]
                    has_expr = bool(non_kg)
                    if non_kg:
                        tip_lines.append("Constraints: " + "; ".join(non_kg))
            except Exception:
                pass
        elif isinstance(cval, list):
            non_kg = [s.strip() for s in cval if s and str(s).strip() and not str(s).strip().startswith(('cen ==', 'sigma =='))]
            has_expr = bool(non_kg)
            if non_kg:
                tip_lines.append("Constraints: " + "; ".join(non_kg))
        if has_expr:
            badges.append("🔒")
        face = f"{lname}  [{' '.join(badges)}]" if badges else lname
        return face, "\n".join(tip_lines)

    def _refresh_line_name_badges(self):
        """Refresh all Line_Name cell badges & region header summaries after constraint/K-group edits."""
        if not isinstance(df, pd.DataFrame) or len(df) == 0:
            return
        for _, rseries in df.iterrows():
            try:
                rid = int(np.int64(rseries['region_ID']))
                lid = int(np.int64(rseries['Line_ID']))
            except Exception:
                continue
            btn = self.buttons_dict.get((rid, f"{lid}~Line_Name"))
            if btn is not None:
                face, tip = self._format_line_name_face(rseries)
                btn.setText(face)
                btn.setToolTip(tip)
        self._refresh_region_summaries()

    def _region_summary_text(self, region_id):
        """1-line summary shown on a Spectral Region accordion header."""
        parts = []
        if isinstance(df_cont, pd.DataFrame) and len(df_cont) > 0:
            creg = df_cont[np.int64(df_cont['region_ID']) == int(region_id)]
            if len(creg) > 0:
                r = creg.iloc[0]
                ctype = str(r.get('cont_type', 'linear') or 'linear')
                x1, x2 = _safe_float(r.get('x1')), _safe_float(r.get('x2'))
                if np.isfinite(x1) and np.isfinite(x2):
                    _d = wave_decimals() - 2
                    parts.append(f"{ctype} · {x1:.{_d}f}–{x2:.{_d}f} {wave_label()}")
                else:
                    parts.append(ctype)
        if isinstance(df, pd.DataFrame) and 'region_ID' in df.columns and len(df) > 0:
            lreg = df[np.int64(df['region_ID']) == int(region_id)]
            nl = len(lreg)
            parts.append(f"{nl} line{'s' if nl != 1 else ''}")
            kgs = sorted({self._kgroup_of(str(n)) for n in lreg['Line_Name']} - {''})
            if kgs:
                parts.append(", ".join(kgs))
        return "  ·  ".join(parts)

    def _refresh_region_summaries(self):
        for i in range(self.scroll_layout.count()):
            w = self.scroll_layout.itemAt(i).widget()
            if isinstance(w, QFrame) and hasattr(w, '_summary_lbl') and hasattr(w, '_region_id'):
                w._summary_lbl.setText(self._region_summary_text(w._region_id))

    def _configure_line_cell_button(self, button, row_series, region_id, col_name):
        button_name = button.feature
        if 'fit' in col_name:
            button.set_cell_role("map")
            button.setCursor(Qt.PointingHandCursor)
            button.setToolTip(f"Click to display {col_name} 2D map on the cube")
            button._map_key = (int(np.int64(region_id)), str(button_name))
            self._mark_map_button(button)
            button.clicked.connect(partial(self.on_fit_button_click, frame_id=region_id, button_name=button_name))
            return
        button.clicked.connect(partial(self.on_button_click, data_frame=df, frame_id=region_id, button_name=button_name))

        if col_name == 'Line_Name':
            face, tip = self._format_line_name_face(row_series)
            button.setText(face)
            button.setToolTip(tip)
            _FastToolTip.install(button)
            _clr = self._line_overlay_color(row_series['Line_ID'])
            if _clr:
                button.setStyleSheet(
                    f"QPushButton {{ border-left: 3px solid {_clr}; text-align: left; padding-left: 7px; }}")
        elif col_name in ('Amp_0', 'Centroid_0', 'Sigma_0'):
            self._style_line_param_button(button, row_series, col_name)
            button.rightClicked.connect(
                partial(self._show_param_bounds_dialog, region_id, button_name))
        else:
            button.set_cell_role("input")
            button.setToolTip(f"Click to edit {col_name} inline (Tab / Enter)")

    def add_spectral_lines_button_header(self, grid_layout):
        headers, _ = self._visible_line_columns()
        for col, col_name in enumerate(headers):
            label = QLabel(col_name)
            label.setTextFormat(Qt.RichText)
            is_fit = '_fit' in col_name or 'fit</sub>' in col_name
            clr = "#7dd3fc" if is_fit else "#94a3b8"
            pad = "padding-left: 4px;" if col > 0 else ""
            label.setStyleSheet(f"color: {clr}; {ui_font_css('small')} font-weight: bold; {pad}")
            grid_layout.addWidget(label, 2, col)

    @staticmethod
    def _line_button_text(row, col_name):
        """Text for one line-parameter button."""
        if col_name in ('Sigma_0', 'Sigma_0_lowlim', 'Sigma_0_highlim'):
            if col_name != 'Sigma_0':
                try:
                    v = float(row[col_name])
                    if np.isinf(v):
                        return '-inf' if v < 0 else 'inf'
                except (TypeError, ValueError):
                    pass
            return _fmt_param(sigma_wl_to_kms(row[col_name], row['Centroid_0']), col_name)
        if 'fit' in col_name.lower() or col_name in ('SNR', 'Rest Wavelength'):
            if col_name == 'Rest Wavelength':
                return _fmt_param(row.get('Rest Wavelength', np.nan), col_name)
            return ''
        return _fmt_param(row[col_name], col_name)

    def add_spectral_lines(self, regionID, grid_layout, del_col=None):
        global df_cont, df
        df_region = df.loc[np.int64(df['region_ID']) == np.int64(regionID)]
        _, button_columns = self._visible_line_columns()
        if del_col is None:
            del_col = len(button_columns)

        for row in range(df_region.shape[0]):
            row_series = df_region.iloc[row]
            main_row_index = 3 + row * 2
            line_id = np.int64(np.float64(row_series['Line_ID']))

            for col, col_name in enumerate(button_columns):
                button_name = f"{line_id}~{col_name}"
                button_text = self._line_button_text(row_series, col_name)
                button = FrameButton(button_text, row, col, regionID, button_name)
                button.setFixedHeight(ui_px(24))
                self._configure_line_cell_button(button, row_series, regionID, col_name)
                grid_layout.addWidget(button, main_row_index, col)
                self.buttons_dict[(regionID, button_name)] = button

            del_line_btn = FrameButton('✕', row, del_col, regionID, f'del_line_{line_id}', cell_role='danger')
            del_line_btn.setFixedSize(ui_px(22), ui_px(22))
            if self._edit_mode():
                del_line_btn.setEnabled(False)
                del_line_btn.setToolTip('Disabled while editing a single spaxel (schema is locked)')
            else:
                del_line_btn.setToolTip('Delete this emission line')
                del_line_btn.clicked.connect(partial(self.on_deleteline_button_click, frame_id=regionID, line_id=line_id))
            grid_layout.addWidget(del_line_btn, main_row_index, del_col)
            self.buttons_dict[(regionID, f'del_line_{line_id}')] = del_line_btn
                
    def refresh_displayed_map(self):
        """Re-render whichever fit map is on screen, from the current df_fit.

        Both map paths (`show_quality_map` and the fitted-parameter maps in
        `on_fit_button_click`) record a zero-argument re-render closure on the
        viewer window; this replays it. Called after a cube fit and after every
        Rectify pass, so the display tracks the fit instead of showing a picture
        of whatever df_fit looked like when the user last clicked.

        Silent no-op when no fit map is displayed (the raw cube image, say).
        """
        fn = getattr(self.viewer_window, '_map_refresher', None)
        if fn is None or len(df_fit) == 0:
            return
        try:
            fn()
        except Exception as e:
            # A stale refresher (its line deleted, say) must never abort a fit.
            print(f'Map refresh skipped: {e}')
            self.viewer_window._map_refresher = None

    def _mark_map_button(self, button):
        """Highlight `button` iff its map is the one the cube view shows."""
        on = getattr(button, '_map_key', None) == getattr(self.viewer_window, '_shown_param_map', None)
        if bool(button.property('activeMap')) != on:
            button.setProperty('activeMap', on)
            button.style().unpolish(button)
            button.style().polish(button)

    def sync_map_buttons(self):
        # The region cards live in the scroll area, which is re-parented into the
        # Workbench: self.findChildren would not see them.
        root = getattr(self, 'scroll_area', None) or self
        for b in root.findChildren(FrameButton):
            if getattr(b, '_map_key', None) is not None:
                try:
                    self._mark_map_button(b)
                except RuntimeError:          # deleted with a rebuilt region card
                    pass

    def on_fit_button_click(self, frame_id, button_name):
        print(f'frame ID: {frame_id}, button name: {button_name}')
        # Remember this map so a later fit/rectify pass can re-render it.
        self.viewer_window._map_refresher = partial(
            self._draw_param_map, frame_id, button_name)
        self._draw_param_map(frame_id, button_name)

    def _draw_param_map(self, frame_id, button_name):
        if len(df_fit) > 0:
            print(df_fit.iloc[0])
            gaussian_number = np.float64(button_name.split('~')[0])
            print(f'gaussian number = {gaussian_number}')
            # Filter df_fit for the specified line_name and region_ID
            filtered_df = df_fit[(df_fit['LineID'] == np.float64(gaussian_number)) & (df_fit['region_ID'] == frame_id)]

            # Convert spaxel_x and spaxel_y to integers for indexing
            filtered_df['spaxel_x'] = filtered_df['spaxel_x'].astype(int)
            filtered_df['spaxel_y'] = filtered_df['spaxel_y'].astype(int)
            
            # Always use the full cube spatial footprint so the map aligns with
            # the background image regardless of which spaxels passed the SNR cut.
            cube_ny = int(FITS_DATA.shape[-2])
            cube_nx = int(FITS_DATA.shape[-1])
            image_array = np.full((cube_ny, cube_nx), np.nan)
            
            
            
            
            # Mapping of button key parts to the column names in df_fit
            key_to_column_mapping = {
                'continuum~Slope_fit': 'slope_fit',
                'continuum~Intercept_fit': 'intercept_fit',
                'Line_Name': 'LineName',
                'Amp_fit': 'amp_fit',
                'Centroid_fit': 'cen_fit',
                'Sigma_fit': 'sigma_fit',
                'v_fit': 'vel_fit'
            }
            
            df_param = key_to_column_mapping[button_name.split('~')[1]]
            
            
            print(f'df_param: {df_param}')
            # Populate the image array with the selected parameter's values.
            # σ maps are shown as velocity dispersion (km/s) via each spaxel's
            # fitted centroid, matching the km/s sigma display elsewhere.
            for _, row in filtered_df.iterrows():
                if df_param == 'sigma_fit':
                    val = sigma_wl_to_kms(row['sigma_fit'], row['cen_fit'])
                else:
                    val = row[df_param]
                image_array[row['spaxel_y'], row['spaxel_x']] = val
                

            # print('shape of img array'+str(np.shape(image_array)))

            if df_param == 'amp_fit':
                cmap = 'viridis'
                # Use linear scale: log10 of ~1e-18 values collapses to NaN after clipping
                scale = 'linear'
            if df_param == 'cen_fit': 
                cmap='bwr'
                scale='linear'
            if df_param == 'vel_fit': 
                cmap='bwr'
                scale='linear'
            if df_param == 'sigma_fit': 
                cmap='plasma'
                scale='linear'
            
            # Colorbar label: the line's name plus the quantity's unit, so a
            # velocity map is not confused with a centroid map.
            _units = {'amp_fit': flux_unit_str(), 'cen_fit': wave_label(),
                      'vel_fit': 'km/s', 'sigma_fit': 'km/s'}
            _names = {'amp_fit': 'amplitude', 'cen_fit': 'centroid',
                      'vel_fit': 'velocity', 'sigma_fit': 'σ'}
            try:
                _line = str(filtered_df['LineName'].iloc[0])
            except (KeyError, IndexError):
                _line = ''
            _u = _units.get(df_param, '')
            self.viewer_window._cbar_label = (
                f"{_line} {_names.get(df_param, df_param)}"
                + (f' [{_u}]' if _u else '')).strip()

            # fig,ax=plt.subplots()
            # ax.imshow(image_array,origin='lower',aspect='auto',cmap=cmap)
            # Tell the viewer WHICH map this is, so its button stays highlighted
            # for exactly as long as this map is what the cube view shows.
            self.viewer_window._drawing_param_map = (int(np.int64(frame_id)), str(button_name))
            try:
                self.viewer_window.draw_image(image_array, cmap=cmap, scale=scale, from_fits=False)
            finally:
                self.viewer_window._drawing_param_map = None

    # Quality-map menu: (label, df_fit column, colormap, center-on-zero?)
    QUALITY_MAPS = [
        ('Core / continuum ratio', 'qa_core_cont_ratio', 'plasma', False),
        ('Signed residual (z)',    'qa_signed_resid_z',  'bwr',    True),
        ('Runs test (z)',          'qa_runs_z',          'bwr',    True),
        ('Reduced χ² (continuum)', 'qa_chisq_cont',      'plasma', False),
        # Weighted by the measurement errors over the fitted pixels only — the
        # one χ² that should sit near 1 for a good fit with a correct noise model.
        ('Reduced χ² (weighted)',  'rchisq_w',           'plasma', False),
        ('Reduced χ² (native)',    'rchisq',             'plasma', False),
    ]

    def show_quality_menu(self):
        """Pop a menu of fit-quality maps next to the Quality Map button."""
        menu = QMenu(self)
        for label, col, cmap, center in self.QUALITY_MAPS:
            act = menu.addAction(label)
            act.triggered.connect(
                lambda _checked=False, c=col, m=cmap, z=center, lb=label:
                self.show_quality_map(c, cmap=m, center_zero=z, label=lb))
        btn = getattr(self, 'rchisq_map_button', None)
        if btn is not None:
            menu.exec_(btn.mapToGlobal(btn.rect().bottomLeft()))
        else:
            menu.exec_()

    def show_quality_map(self, column, cmap='plasma', center_zero=False, label='',
                         quiet=False):
        """Render a per-spaxel goodness-of-fit map from a df_fit column.

        `quiet` suppresses the "nothing to show" popup — set when this is being
        replayed as an automatic refresh rather than requested by the user."""
        from PyQt5.QtWidgets import QMessageBox
        if len(df_fit) == 0 or column not in df_fit.columns:
            if not quiet:
                QMessageBox.information(
                    self, 'Fit Quality Map',
                    f'No "{label or column}" values available.\n'
                    'Fit the cube (or load a fit produced by this version) first.')
            return

        cube_ny = int(FITS_DATA.shape[-2])
        cube_nx = int(FITS_DATA.shape[-1])
        image_array = np.full((cube_ny, cube_nx), np.nan)

        # One value per spaxel (repeated across that spaxel's line rows).
        per_spaxel = df_fit.drop_duplicates(subset=['spaxel_x', 'spaxel_y'])
        for _, row in per_spaxel.iterrows():
            try:
                x, y = int(row['spaxel_x']), int(row['spaxel_y'])
            except (TypeError, ValueError):
                continue
            if 0 <= y < cube_ny and 0 <= x < cube_nx:
                image_array[y, x] = _safe_float(row.get(column))

        finite = image_array[np.isfinite(image_array)]
        if finite.size:
            if center_zero:
                # Symmetric scale around 0 for signed/z maps (clip at 98th pct |·|).
                vmax = np.nanpercentile(np.abs(finite), 98)
                if np.isfinite(vmax) and vmax > 0:
                    image_array = np.clip(image_array, -vmax, vmax)
            else:
                vmax = np.nanpercentile(finite, 98)
                if np.isfinite(vmax) and vmax > 0:
                    image_array = np.clip(image_array, None, vmax)

        self.viewer_window._cbar_label = label or column
        self.viewer_window.draw_image(image_array, cmap=cmap, scale='linear',
                                      from_fits=False)
        self.viewer_window._quality_map_label = label or column
        # Remember this map so a later fit/rectify pass can re-render it.
        self.viewer_window._map_refresher = partial(
            self.show_quality_map, column, cmap, center_zero, label, quiet=True)

    def save_file(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(self, "Save File", "", "CSV Files (*.csv);;All Files (*)", options=options)
    
        if file_path:
            with open(file_path, 'w', newline='') as file:
                writer = csv.writer(file)
    
                # Convert region_ID to int64
                df_cont['region_ID'] = np.int64(df_cont['region_ID'])
                df['region_ID'] = np.int64(df['region_ID'])
    
                # Write df_obs (Observation parameters)
                writer.writerow(df_obs.columns)  # Write header
                for row in df_obs.itertuples(index=False, name=None):
                    writer.writerow(row)  # Flatten and write each row
    
                # Insert an empty row to separate the sections
                writer.writerow([])
                
                # Self-sky provenance rides in the units block so a corrected
                # cube's fit can never be mistaken for an uncorrected one.
                _ss = selfsky_provenance()
                writer.writerow(['wavelength scale factor', 'flux scale factor',
                                 'flux unit', 'wavelength unit', 'velocity unit']
                                + list(_ss.keys()))

                writer.writerow([self.viewer_window.WLscalefactor,
                                 self.viewer_window.fluxscalefactor,
                                 flux_unit_str(), wave_unit_name(), 'km/s']
                                + list(_ss.values()))
    
                # Insert an empty row to separate the sections
                writer.writerow([])
                
                # Write df_cont (Continuum parameters)
                _cont_out = to_export_units(df_cont)
                writer.writerow(_cont_out.columns)  # Header for df_cont
                writer.writerows(_cont_out.values)  # Data for df_cont
    
                # Insert an empty row to separate the sections
                writer.writerow([])
    
                # Write df header (Emission line parameters); σ in km/s
                _df_out = to_export_units(df.sort_values(by='region_ID', ascending=True))
                writer.writerow(_df_out.columns)  # Header for df
                writer.writerows(_df_out.values)  # Data for df
    
            print(f"File saved: {file_path}")

    
    def open_file(self):
        global df, df_cont, df_obs
        """Open a CSV file and load it into the dataframes"""
        print('Opening file...')
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Open File", "", "CSV Files (*.csv);;All Files (*)", options=options)
    
        # Clear existing plot actors
        for frame_id in np.unique(df_cont['region_ID']):
            df_cont.loc[(df_cont["region_ID"] == frame_id)]['lineactor'].item().remove()
    
        if file_path:
            try:
                with open(file_path, 'r') as file:
                    reader = csv.reader(file)
                    rows = list(reader)
    
                # Identify section indices (empty rows)
                empty_indices = [i for i, row in enumerate(rows) if not any(row)]
    
                if len(empty_indices) < 2:
                    print("Error: Invalid file format.")
                    return
    
                # Split the CSV data into three sections
                obs_data = rows[:empty_indices[0]]
                scale_data = rows[empty_indices[0]+1:empty_indices[1]]
                cont_data = rows[empty_indices[1]+1:empty_indices[2]]
                line_data = rows[empty_indices[2]+1:]
    
                # Load Observation Data (df_obs)
                df_obs_columns = obs_data[0]
                df_obs_values = obs_data[1:]
                df_obs = pd.DataFrame(df_obs_values, columns=df_obs_columns)
    
                # Ensure numeric columns are properly cast
                for col in ['redshift', 'resolvingpower']:
                    if col in df_obs.columns:
                        df_obs[col] = pd.to_numeric(df_obs[col], errors='coerce')
    
                # Load Continuum Data (df_cont)
                df_cont_columns = cont_data[0]
                df_cont_values = cont_data[1:]
                df_cont = pd.DataFrame(df_cont_values, columns=df_cont_columns)
                df_cont = from_export_units(df_cont)
    
                # Convert data types for df_cont
                df_cont['x1'] = np.float64(df_cont['x1'])
                df_cont['x2'] = np.float64(df_cont['x2'])
                df_cont['Slope_0'] = np.float64(df_cont['Slope_0'])
                df_cont['Intercept_0'] = np.float64(df_cont['Intercept_0'])
                df_cont['Slope_fit'] = pd.to_numeric(df_cont['Slope_fit'], errors='coerce')
                df_cont['Intercept_fit'] = pd.to_numeric(df_cont['Intercept_fit'], errors='coerce')
                df_cont['region_ID'] = np.int64(df_cont['region_ID'])
    
                # Load Emission Line Data (df)
                df_columns = line_data[0]
                df_values = line_data[1:]
                df = pd.DataFrame(df_values, columns=df_columns)
                df = from_export_units(df)          # σ km/s → Å, strip unit suffixes
                check_csv_wave_unit([df_cont, df], 'this model CSV')
    
                # Convert numeric columns in df
                float_columns = [
                    'spaxel_x', 'spaxel_y', 'Line_ID', 'Rest Wavelength',
                    'Amp_0', 'Amp_0_lowlim', 'Amp_0_highlim',
                    'Centroid_0', 'Centroid_0_lowlim', 'Centroid_0_highlim',
                    'Sigma_0', 'Sigma_0_lowlim', 'Sigma_0_highlim', 'region_ID'
                ]
                for col in float_columns:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                        if col in ['Line_ID', 'region_ID']:
                            df[col] = np.int64(df[col])
    
                # Clear the existing layout
                self.buttons_dict.clear()
                for i in reversed(range(self.scroll_layout.count())):
                    widget = self.scroll_layout.itemAt(i).widget()
                    if isinstance(widget, QFrame):
                        self.scroll_layout.removeWidget(widget)
                        widget.deleteLater()

                # Populate the UI with the loaded data
                self._refresh_fit_action_bar()
                for ID in np.unique(df_cont['region_ID']):
                    ID = np.int64(ID)
                    self.add_spectral_frame(f'Spectral Region {ID+1}', df_cont, df, ID, addframe=False)
                    self.viewer_window.rebuild_plot(region_ID=ID, from_file=True, show_init=True, show_fit=False, x=0, y=0)

                print(f"File loaded: {file_path}")

            except Exception as e:
                print(f"Error opening file: {e}")

    def toggle_fullscreen(self):
        """Toggles full screen mode"""
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def keyPressEvent(self, event):
        """Handle key press events (Cmd/Ctrl+O and Cmd/Ctrl+S belong to the top menu bar)."""
        if event.key() == Qt.Key_F and not event.modifiers():
            print(df)
            return
        super().keyPressEvent(event)

    def sync_obs_buttons(self):
        """Sync the Source / z / R pills on the Viewer Bar from df_obs."""
        _name = df_obs.loc[0, 'sourcename']     if len(df_obs) > 0 else ''
        _z    = df_obs.loc[0, 'redshift']       if len(df_obs) > 0 else ''
        _rp   = df_obs.loc[0, 'resolvingpower'] if len(df_obs) > 0 else ''
        self.source_name_button.setText(f'Source: {_name}')
        self.source_redshift_button.setText(f'z: {_z}')
        self.resolving_power_button.setText(f'R: {_rp}')
        if R_PROVENANCE:
            self.resolving_power_button.setToolTip(
                f'Resolving power R = {_rp}\nDerived from: {R_PROVENANCE}\n'
                'Nominal for the configuration — click to override.')
        else:
            self.resolving_power_button.setToolTip('Resolving power R — click to edit')

    def _create_pinned_fit_bar(self):
        """Build the single-row pinned Fit Action Strip above the region scroll area.

        All I/O, cube conditioning (Self-Sky, Measurement Errors), post-fit tools
        (Rectify, Neighbour Average, Clear All Fits), and overlays live in the
        native macOS top-of-screen menu bar; this strip holds only the immediate
        model-building, fitting, and map-inspection controls.
        """
        frame = QFrame()
        frame.setFrameShape(QFrame.StyledPanel)
        frame.setFrameShadow(QFrame.Raised)
        frame.setObjectName('obs_toolbar_frame')
        frame.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

        row = QHBoxLayout(frame)
        row.setContentsMargins(6, 3, 6, 3)
        row.setSpacing(6)

        def _vsep():
            s = QFrame(); s.setFrameShape(QFrame.VLine); s.setFrameShadow(QFrame.Sunken)
            return s

        # ── Model setup: [+ Region][▾] + [Smart Constraints…] ───────────────
        reg_group = QHBoxLayout()
        reg_group.setContentsMargins(0, 0, 0, 0)
        reg_group.setSpacing(1)

        self.add_region_button = QPushButton('+ Region')
        self.add_region_button.setFixedHeight(ui_px(26))
        self.add_region_button.clicked.connect(self._on_add_region_button_click)
        reg_group.addWidget(self.add_region_button)

        self.add_region_menu_btn = QPushButton('▾')
        self.add_region_menu_btn.setFixedSize(ui_px(20), ui_px(26))
        self.add_region_menu_btn.setToolTip('More ways to add a region (Stellar pPXF, Template…)')
        self.add_region_menu_btn.clicked.connect(self._show_add_region_menu)
        reg_group.addWidget(self.add_region_menu_btn)
        row.addLayout(reg_group)

        self.smart_constraints_button = QPushButton('Smart Constraints…')
        self.smart_constraints_button.setFixedHeight(ui_px(26))
        self.smart_constraints_button.clicked.connect(self.open_smart_constraints_dialog)
        row.addWidget(self.smart_constraints_button)

        row.addWidget(_vsep())

        # ── Single-spaxel actions ────────────────────────────────────────────
        self.fit_spaxel_button       = QPushButton('Fit Spaxel')
        self.clear_spaxel_fit_button = QPushButton('Edit Spaxel')
        self.cancel_edit_button      = QPushButton('Cancel Edit')

        self.fit_spaxel_button.setToolTip('Fit the emission-line model to the currently selected spaxel (Cmd/Ctrl+Return)')
        self.clear_spaxel_fit_button.setToolTip(
            'Enter single-spaxel edit mode: clear this spaxel\'s fit so you can adjust\n'
            'its continuum or line guesses, then refit with "Fit Spaxel"')
        self.cancel_edit_button.setToolTip('Discard the in-progress edit and restore this spaxel\'s original fit')
        self.cancel_edit_button.setStyleSheet(
            "QPushButton { border: 1px solid #d7801a; color: #ffa02f; }")

        self.fit_spaxel_button.clicked.connect(self.fit_single_spaxel)
        self.clear_spaxel_fit_button.clicked.connect(self.clear_spaxel_fit)
        self.cancel_edit_button.clicked.connect(self.cancel_spaxel_edit)

        for _b in (self.fit_spaxel_button, self.clear_spaxel_fit_button, self.cancel_edit_button):
            _b.setFixedHeight(ui_px(26))
            row.addWidget(_b)

        row.addWidget(_vsep())

        # ── Cube fit + persistent solver-options popover ─────────────────────
        cube_group = QHBoxLayout()
        cube_group.setContentsMargins(0, 0, 0, 0)
        cube_group.setSpacing(2)

        self.fit_cube_button = QPushButton('▶ Fit Cube')
        self.fit_cube_button.setFixedHeight(ui_px(26))
        self.fit_cube_button.setStyleSheet(
            "QPushButton { background-color: #d7801a; color: white; font-weight: bold;"
            "  border-radius: 4px; padding: 0 10px; }"
            "QPushButton:hover { background-color: #ffa02f; }")
        self.fit_cube_button.setToolTip('Fit all gated spaxels across the cube (Cmd/Ctrl+Shift+Return)')
        self.fit_cube_button.clicked.connect(partial(self.fit_cube))
        cube_group.addWidget(self.fit_cube_button)

        self.fit_options_button = QPushButton('⚙▾')
        self.fit_options_button.setFixedHeight(ui_px(26))
        self.fit_options_button.setToolTip('Configure cube solver options (Sequential, V-seed, CiK prior, Cores)')
        self.fit_options_button.clicked.connect(self._show_fit_options_popup)
        cube_group.addWidget(self.fit_options_button)
        row.addLayout(cube_group)

        self._solver_summary_btn = QPushButton('')
        self._solver_summary_btn.setFixedHeight(ui_px(24))
        self._solver_summary_btn.setStyleSheet(
            f"QPushButton {{ color: #bbb; background: transparent; border: 1px dashed #555;"
            f" border-radius: 3px; padding: 0 6px; {ui_font_css('small')} }}"
            "QPushButton:hover { border-color: #d7801a; color: #fff; }")
        self._solver_summary_btn.setToolTip('Active cube-fit solver configuration — click to adjust')
        self._solver_summary_btn.clicked.connect(self._show_fit_options_popup)
        row.addWidget(self._solver_summary_btn)

        # Build the persistent solver-options popup (preserves state across rebuilds)
        self._build_fit_options_popup()

        row.addWidget(_vsep())

        # ── Map inspection & masking ─────────────────────────────────────────
        self.rchisq_map_button = QPushButton('Quality Map ▾')
        self.rchisq_map_button.setFixedHeight(ui_px(26))
        self.rchisq_map_button.setToolTip(
            'Show a goodness-of-fit map: core/continuum ratio (≈1 good, ≫1 bad),\n'
            'signed-residual z, runs z, continuum χ², or weighted reduced χ²')
        self.rchisq_map_button.clicked.connect(self.show_quality_menu)
        row.addWidget(self.rchisq_map_button)

        self.mask_button = QPushButton('Mask…')
        self.mask_button.setFixedHeight(ui_px(26))
        self.mask_button.setToolTip(
            'Mask spaxels by map criterion or per-line S/N gate (Cmd/Ctrl+M)')
        self.mask_button.clicked.connect(partial(self.mask_spaxels))
        row.addWidget(self.mask_button)

        row.addStretch()

        # ── Compact parameter-bounds column toggle ───────────────────────────
        self.bounds_toggle_btn = QPushButton('Bounds')
        self.bounds_toggle_btn.setCheckable(True)
        self.bounds_toggle_btn.setChecked(self._show_param_bounds)
        self.bounds_toggle_btn.setFixedHeight(ui_px(24))
        self.bounds_toggle_btn.setToolTip(
            'Show/hide the 6 min/max parameter bound columns in Spectral Region cards (Cmd/Ctrl+B).\n'
            'When hidden, click any initial-guess cell to view or edit its bounds.')
        self.bounds_toggle_btn.toggled.connect(self.set_show_param_bounds)
        row.addWidget(self.bounds_toggle_btn)

        return frame

    def _build_fit_options_popup(self):
        """Create the persistent popup panel holding cube solver controls."""
        self._fit_options_popup = QFrame(self.viewer_window, Qt.Popup)
        self._fit_options_popup.setFrameShape(QFrame.StyledPanel)
        pv = QVBoxLayout(self._fit_options_popup)
        pv.setContentsMargins(10, 8, 10, 8)
        pv.setSpacing(6)

        hdr = QLabel('<b>Cube Solver Settings</b>')
        pv.addWidget(hdr)

        self.sequential_fit_checkbox = QCheckBox('Sequential core → outflow')
        self.sequential_fit_checkbox.setChecked(getattr(self, '_sequential_fit', False))
        self.sequential_fit_checkbox.setToolTip(
            'Fit narrow core first, then broad component to residual, then joint polish.')
        self.sequential_fit_checkbox.toggled.connect(
            lambda checked: [setattr(self, '_sequential_fit', bool(checked)),
                             self._update_solver_summary()])
        pv.addWidget(self.sequential_fit_checkbox)

        self.velocity_seed_checkbox = QCheckBox('Velocity-seeded centroids (V-seed)')
        self.velocity_seed_checkbox.setChecked(getattr(self, '_velocity_seed_fit', False))
        self.velocity_seed_checkbox.setToolTip(
            'Pre-measure each spaxel\'s velocity shift via matched filter before fitting.')
        self.velocity_seed_checkbox.toggled.connect(
            lambda checked: [setattr(self, '_velocity_seed_fit', bool(checked)),
                             self._update_solver_summary()])
        pv.addWidget(self.velocity_seed_checkbox)

        cik_row = QHBoxLayout()
        cik_row.setContentsMargins(0, 0, 0, 0)
        self.cik_prior_checkbox = QCheckBox('CiK context prior')
        self.cik_prior_checkbox.setChecked(False)
        self.cik_prior_checkbox.toggled.connect(
            lambda checked: [self._on_cik_prior_toggled(checked),
                             self._update_solver_summary()])
        cik_row.addWidget(self.cik_prior_checkbox)
        cik_row.addStretch()
        cik_row.addWidget(QLabel('λ:'))
        self.cik_lambda_spin = QtWidgets.QDoubleSpinBox()
        self.cik_lambda_spin.setRange(0.0, 100.0)
        self.cik_lambda_spin.setDecimals(2)
        self.cik_lambda_spin.setSingleStep(0.1)
        self.cik_lambda_spin.setValue(1.0)
        self.cik_lambda_spin.setToolTip('Prior weight λ: minimizes χ² − 2λ·ln p(M|C).')
        self.cik_lambda_spin.valueChanged.connect(lambda _v: self._update_solver_summary())
        cik_row.addWidget(self.cik_lambda_spin)
        pv.addLayout(cik_row)

        cores_row = QHBoxLayout()
        cores_row.setContentsMargins(0, 0, 0, 0)
        cores_row.addWidget(QLabel('Parallel worker cores:'))
        cores_row.addStretch()
        self._cores_spin = QtWidgets.QSpinBox()
        _ncpu = os.cpu_count() or 2
        self._cores_spin.setRange(1, max(1, _ncpu))
        self._cores_spin.setValue(min(max(1, _ncpu), HyperCube_fit.default_workers()))
        self._cores_spin.setToolTip(f'Worker processes for Fit Cube (1 = serial; machine reports {_ncpu} cores).')
        self._cores_spin.valueChanged.connect(lambda _v: self._update_solver_summary())
        cores_row.addWidget(self._cores_spin)
        pv.addLayout(cores_row)

        self._refresh_cik_prior_control()
        self._update_solver_summary()

    def _show_fit_options_popup(self):
        self._refresh_cik_prior_control()
        self._fit_options_popup.adjustSize()
        pos = self.fit_options_button.mapToGlobal(self.fit_options_button.rect().bottomLeft())
        scr = QGuiApplication.screenAt(pos) or QGuiApplication.primaryScreen()
        if scr is not None:
            g = scr.availableGeometry()
            pos.setX(min(max(pos.x(), g.left()), max(g.left(), g.right() + 1 - self._fit_options_popup.width())))
            pos.setY(min(max(pos.y(), g.top()), max(g.top(), g.bottom() + 1 - self._fit_options_popup.height())))
        self._fit_options_popup.move(pos)
        self._fit_options_popup.show()

    def _show_add_region_menu(self):
        menu = QMenu(self.viewer_window)
        a_blank = menu.addAction('Add Blank Spectral Region')
        a_blank.setEnabled(not self._edit_mode())
        a_blank.triggered.connect(self._on_add_region_button_click)
        a_stel = menu.addAction('Fit Stellar Continuum (pPXF)…')
        a_stel.triggered.connect(self.open_stellar_templates)
        menu.addSeparator()
        a_tpl = menu.addAction('Load Rest-Frame Template…')
        a_tpl.setEnabled(not self._edit_mode())
        a_tpl.triggered.connect(self.load_template)
        menu.exec_(self.add_region_menu_btn.mapToGlobal(self.add_region_menu_btn.rect().bottomLeft()))

    def _update_solver_summary(self):
        parts = []
        if getattr(self, 'sequential_fit_checkbox', None) and self.sequential_fit_checkbox.isChecked():
            parts.append('Seq')
        if getattr(self, 'velocity_seed_checkbox', None) and self.velocity_seed_checkbox.isChecked():
            parts.append('V-seed')
        if getattr(self, 'cik_prior_checkbox', None) and self.cik_prior_checkbox.isChecked():
            parts.append(f'CiK λ={self.cik_lambda_spin.value():g}')
        parts.append(f'{self._fit_worker_count()}c')
        if getattr(self, '_solver_summary_btn', None) is not None:
            self._solver_summary_btn.setText(' · '.join(parts))

    def _refresh_fit_action_bar(self):
        """Sync button enablement and edit-mode controls without rebuilding the bar."""
        self.sync_obs_buttons()
        ed = self._edit_mode()
        self.add_region_button.setEnabled(not ed)
        self.add_region_button.setToolTip(
            'Disabled while editing a single spaxel (schema is locked)' if ed else
            'Add a new blank spectral region (or draw on the spectrum with D / S / P)')
        self.smart_constraints_button.setEnabled(not ed)
        self.smart_constraints_button.setToolTip(
            'Disabled while editing a single spaxel (schema is locked)' if ed else
            'Auto-assign kinematic groups, doublet ratios, and parameter bounds')
        self.clear_spaxel_fit_button.setVisible(not ed)
        self.cancel_edit_button.setVisible(ed)
        self.cancel_edit_button.setEnabled(ed)
        if ed and getattr(self.viewer_window, '_edit_spaxel', None) is not None:
            ex, ey = self.viewer_window._edit_spaxel
            self.cancel_edit_button.setText(f'Cancel Edit ({ex},{ey})')
        else:
            self.cancel_edit_button.setText('Cancel Edit')
        self._update_solver_summary()
        self._update_fit_actions()

    def _rebuild_region_cards_only(self):
        """Rebuild Spectral Region cards in-place without disturbing spectrum artists."""
        self.buttons_dict.clear()
        for i in reversed(range(self.scroll_layout.count())):
            widget = self.scroll_layout.itemAt(i).widget()
            if isinstance(widget, QFrame):
                self.scroll_layout.removeWidget(widget)
                widget.deleteLater()
        if len(df_cont) == 0:
            return
        for ID in np.unique(df_cont['region_ID']):
            ID = int(np.int64(ID))
            self.add_spectral_frame(f'Spectral Region {ID + 1}', df_cont, df, ID, addframe=False)
        # Re-populate displayed fitted parameter text if a fit exists for the active spaxel
        if isinstance(df_fit, pd.DataFrame) and len(df_fit) > 0:
            vw = self.viewer_window
            if vw.current_spaxel is not None:
                cx, cy = int(vw.current_spaxel[0]), int(vw.current_spaxel[1])
            else:
                cx, cy = int(df_fit.iloc[0]['spaxel_x']), int(df_fit.iloc[0]['spaxel_y'])
            sp_rows = df_fit[(df_fit['spaxel_x'] == cx) & (df_fit['spaxel_y'] == cy)]
            for _, frow in sp_rows.iterrows():
                rid = np.int64(frow['region_ID'])
                lid = np.int64(frow['LineID'])
                _map = {
                    f'{lid}~Amp_fit':      frow.get('amp_fit', np.nan),
                    f'{lid}~Centroid_fit': frow.get('cen_fit', np.nan),
                    f'{lid}~v_fit':        frow.get('vel_fit', np.nan),
                    f'{lid}~Sigma_fit':    sigma_wl_to_kms(frow.get('sigma_fit', np.nan),
                                                           frow.get('cen_fit', np.nan)),
                }
                for btn_name, val in _map.items():
                    btn = self.buttons_dict.get((rid, btn_name))
                    if btn is not None:
                        try:
                            fval = float(val)
                            txt = f"{fval:.4g}" if np.isfinite(fval) else "—"
                        except (TypeError, ValueError):
                            txt = "—"
                        btn.setText(txt)

    def set_show_param_bounds(self, on):
        """Show or hide the 6 min/max bound columns across all Spectral Region cards."""
        new_val = bool(on)
        if getattr(self, '_show_param_bounds', False) == new_val:
            return
        self._show_param_bounds = new_val
        if getattr(self, 'bounds_toggle_btn', None) is not None:
            self.bounds_toggle_btn.blockSignals(True)
            self.bounds_toggle_btn.setChecked(new_val)
            self.bounds_toggle_btn.blockSignals(False)
        act = getattr(self.viewer_window, '_act_show_bounds', None)
        if act is not None:
            act.blockSignals(True)
            act.setChecked(new_val)
            act.blockSignals(False)
        self._rebuild_region_cards_only()

    def _build_obs_and_fit_toolbar(self, df_obs):
        """Refresh the pinned Fit Action Strip and Viewer Bar metadata pills."""
        self._refresh_fit_action_bar()

    def add_spaxel_info_frame(self, title_text, df_cont, df, df_obs):
        """Refresh the pinned Fit Action Strip (legacy entry point kept for callers)."""
        self._refresh_fit_action_bar()

    def _on_add_region_button_click(self):
        """Manually add a new blank spectral region panel without drawing on the spectrum.
        
        Creates a placeholder continuum entry in df_cont with NaN geometry so the
        spectral region frame appears in the dock immediately.  The user can then
        populate x1/x2/slope/intercept by clicking the parameter buttons, or draw
        a real continuum with the 'D' key which will override these values.
        """
        global df_cont, df
        new_id = len(df_cont)  # Next region ID
        
        # Add a placeholder continuum row so add_spectral_frame has data to display
        placeholder_cont = pd.DataFrame({
            'Continuum Name': ['Continuum'],
            'x1': [np.nan],
            'x2': [np.nan],
            'Slope_0': [0.0],
            'Intercept_0': [0.0],
            'Slope_fit': [np.nan],
            'Intercept_fit': [np.nan],
            'region_ID': [new_id],
            'lineactor': [None],
            'cont_type': ['linear'],
            'knots_x': [[]],
            'knots_y_0': [[]],
            'knots_y_fit': [[]],
            'poly_degree': [np.nan],
            'poly_coef_0': [[]],
            'poly_coef_fit': [[]],
        })
        
        if len(df_cont) == 0:
            df_cont = placeholder_cont
        else:
            df_cont = pd.concat([df_cont, placeholder_cont], ignore_index=True)
        
        # Add the spectral region frame (addframe=False because we already updated df_cont above)
        self.add_spectral_frame(
            f"Spectral Region {new_id + 1}", df_cont, df, ID=new_id, addframe=False
        )

    # Default bad-fit threshold on the scale-free core/continuum residual ratio
    # Default thresholds suggested in the Rectify dialog per quality metric.
    _RECTIFY_DEFAULTS = {
        'qa_core_cont_ratio': 2.0,
        'qa_signed_resid_z':  3.0,
        'qa_runs_z':          3.0,
        'qa_chisq_cont':      5.0,
        # Weighted χ²_red is normalised (≈1 for a good fit with a correct noise
        # model), so it flags much closer to 1 than the unnormalised natives.
        'rchisq_w':           3.0,
        'rchisq':             5.0,
    }

    def _rectify_available_maps(self):
        """Enumerate every per-spaxel map the user can currently flag spaxels on.

        Returns a list of descriptors, each a dict:
            label        : human-readable name shown in the combo
            values       : {(x, y): float}  per-spaxel values
            signed       : bool — value can be ±  (→ default to a |·| operator)
            default_op   : suggested operator token ('>','<','abs>','abs<')
            default_thr  : suggested (positive) threshold magnitude

        Sources: the calibrated quality metrics, every fitted emission-line
        parameter (amplitude, centroid, velocity, σ in km/s), and — if a
        stellar cube fit exists — the stellar kinematics (V, σ).
        """
        maps = []

        def _num(frame, name):
            if name in frame.columns:
                return pd.to_numeric(frame[name], errors='coerce').astype(float)
            return pd.Series(np.nan, index=frame.index, dtype=float)

        def _per_spaxel_col(frame, col, conv=None):
            """{(x, y): value} for one map, vectorised.

            Was a row-by-row iterrows loop, called once per map: ~9 s for a
            19k-spaxel KCWI fit, redone every time the Mask dialog opened. `conv`
            now derives the value from the whole frame (a derived quantity such as
            flux has no stored column); non-numeric entries become NaN, and a
            later row for the same spaxel wins, exactly as before.
            """
            if 'spaxel_x' not in frame.columns or 'spaxel_y' not in frame.columns:
                return {}
            xs = pd.to_numeric(frame['spaxel_x'], errors='coerce')
            ys = pd.to_numeric(frame['spaxel_y'], errors='coerce')
            if conv is not None:
                try:
                    vals = pd.Series(np.asarray(conv(frame), dtype=float), index=frame.index)
                except Exception:
                    vals = pd.Series(np.nan, index=frame.index, dtype=float)
            else:
                vals = _num(frame, col)
            ok = (xs.notna() & ys.notna()).to_numpy()
            keys = zip(xs.to_numpy()[ok].astype(int).tolist(), ys.to_numpy()[ok].astype(int).tolist())
            return dict(zip(keys, vals.to_numpy()[ok].tolist()))

        # ── Quality metrics (per-spaxel; one value repeated across line rows) ──
        if isinstance(df_fit, pd.DataFrame) and len(df_fit) > 0:
            per = df_fit.drop_duplicates(subset=['spaxel_x', 'spaxel_y'])
            for lbl, col, _cmap, signed in self.QUALITY_MAPS:
                if col in df_fit.columns:
                    maps.append({
                        'label': f'Quality: {lbl}',
                        'values': _per_spaxel_col(per, col),
                        'signed': signed,
                        'default_op': 'abs>' if signed else '>',
                        'default_thr': self._RECTIFY_DEFAULTS.get(col, 2.0),
                    })

            # ── Emission-line fitted-parameter maps (one per line) ──
            # (column, suffix label, signed, default op, default thr, km/s conv)
            line_specs = [
                ('amp_fit',   'amplitude',      False, '<',    None),
                ('flux',      'flux',           False, '<',    None),
                ('cen_fit',   f'centroid ({wave_label()})',   False, '>',    None),
                ('vel_fit',   'velocity (km/s)', True, 'abs>', 500.0),
                ('sigma_fit', 'σ (km/s)',       False, '>',    300.0),
            ]
            if 'LineID' in df_fit.columns:
                seen = []
                for _, lr in df_fit.drop_duplicates(subset=['LineID', 'region_ID']).iterrows():
                    lid = lr.get('LineID')
                    rid = lr.get('region_ID')
                    name = str(lr.get('LineName', f'Line {lid}'))
                    sub = df_fit[(df_fit['LineID'] == lid) &
                                 (df_fit['region_ID'] == rid)]
                    for col, suffix, signed, dop, dthr in line_specs:
                        # 'flux' is derived, not stored; it needs amp and sigma.
                        if col == 'flux':
                            if not {'amp_fit', 'sigma_fit'} <= set(df_fit.columns):
                                continue
                        elif col not in df_fit.columns:
                            continue
                        if col == 'sigma_fit':
                            # sigma_wl_to_kms, vectorised: NaN where the centroid
                            # is missing or zero.
                            def conv(fr):
                                s, c = _num(fr, 'sigma_fit'), _num(fr, 'cen_fit')
                                good = np.isfinite(s) & np.isfinite(c) & (c != 0)
                                return np.where(good, C_KMS * s / c.where(good, 1.0), np.nan)
                        elif col == 'flux':
                            # Integrated Gaussian flux, amp * sigma_lambda * sqrt(2pi).
                            # Not a stored column, so derive it from the row; sigma
                            # is held in A, which is exactly what this needs.
                            def conv(fr):
                                return (_num(fr, 'amp_fit') * _num(fr, 'sigma_fit')
                                        * np.sqrt(2.0 * np.pi))
                        else:
                            conv = None
                        vals = _per_spaxel_col(sub, col, conv=conv)
                        finite = [v for v in vals.values() if np.isfinite(v)]
                        if dthr is not None:
                            thr = dthr
                        elif finite:
                            thr = float(np.round(np.nanmedian(np.abs(finite)), 4))
                        else:
                            thr = 0.0
                        maps.append({
                            'label': f'{name} — {suffix}',
                            'values': vals,
                            'signed': signed,
                            'default_op': dop,
                            'default_thr': thr,
                        })

        # ── Stellar kinematics maps (per-spaxel, from df_stellar) ──
        if isinstance(df_stellar, pd.DataFrame) and len(df_stellar) > 0 \
                and 'spaxel_x' in df_stellar.columns:
            stellar_specs = [
                ('stellar_V',     'Stellar — V (km/s)',  True,  'abs>', 500.0),
                ('stellar_sigma', 'Stellar — σ (km/s)',  False, '>',    300.0),
            ]
            for col, lbl, signed, dop, dthr in stellar_specs:
                if col in df_stellar.columns:
                    maps.append({
                        'label': lbl,
                        'values': _per_spaxel_col(df_stellar, col),
                        'signed': signed,
                        'default_op': dop,
                        'default_thr': dthr,
                    })

        return maps

    @staticmethod
    def _rectify_flagged(values, op, thresh):
        """Return the set of (x, y) keys in `values` selected by op/thresh.

        Non-finite values are never selected here (the dialog offers a separate
        opt-in for failed fits). Operators:
            '>'    value >  thresh
            '<'    value <  thresh
            'abs>' |value| >  thresh
            'abs<' |value| <  thresh
        """
        out = set()
        for xy, v in values.items():
            fv = _safe_float(v)
            if not np.isfinite(fv):
                continue
            if op == '>':
                hit = fv > thresh
            elif op == '<':
                hit = fv < thresh
            elif op == 'abs>':
                hit = abs(fv) > thresh
            elif op == 'abs<':
                hit = abs(fv) < thresh
            else:
                hit = False
            if hit:
                out.add(xy)
        return out

    def _show_scrollable_help(self, parent, title, html):
        """A help window that scrolls instead of growing taller than the screen.

        QMessageBox lays its text out at full height and simply overflows, so a
        long help text is unreadable at the bottom. This caps the window at a
        fraction of the available screen height and scrolls inside it.
        """
        d = QDialog(parent)
        d.setWindowTitle(title)
        lay = QVBoxLayout(d)
        lay.setContentsMargins(0, 0, 0, 0)

        body = QLabel(html)
        body.setWordWrap(True)
        body.setTextFormat(Qt.RichText)
        body.setTextInteractionFlags(Qt.TextBrowserInteraction)
        body.setAlignment(Qt.AlignTop)
        body.setContentsMargins(ui_px(14), ui_px(14), ui_px(14), ui_px(14))

        area = QScrollArea(d)
        area.setWidget(body)
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)
        lay.addWidget(area)

        btns = QHBoxLayout()
        btns.setContentsMargins(ui_px(10), 0, ui_px(10), ui_px(10))
        btns.addStretch()
        ok = QPushButton('Close', d)
        ok.setDefault(True)
        ok.clicked.connect(d.accept)
        btns.addWidget(ok)
        lay.addLayout(btns)

        # Fit the screen, not the text: at most 70% of the available height.
        screen = QGuiApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        w = ui_px(560)
        h = int(avail.height() * 0.7) if avail is not None else ui_px(600)
        d.resize(w, max(ui_px(260), min(h, ui_px(760))))
        d.exec_()

    def open_neighbor_average_dialog(self):
        """S/N-weighted neighbour average of the ordinary fits (HyperCube_NeighborAverage)."""
        global df_fit
        from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox,
                                     QDoubleSpinBox, QDialogButtonBox, QMessageBox)
        import HyperCube_NeighborAverage as hcna
        if not isinstance(df_fit, pd.DataFrame) or len(df_fit) == 0:
            QMessageBox.information(self, 'Neighbour Average', 'No fitted spaxels found. Run Fit Cube first.')
            return
        applied = hcna.is_applied(df_fit)
        dlg = QDialog(self)
        dlg.setWindowTitle('Neighbour Average')
        lay = QVBoxLayout(dlg)
        info = QLabel(
            'Each spaxel\'s value becomes  (w₀p₀ + k·Σwᵢpᵢ) / (w₀ + k·Σwᵢ)  over itself and its 8\n'
            'neighbours (same line), with w = (S/N)² from the fitted amplitude and the fit\'s noise.\n'
            'k = 0 is the ordinary fit. Larger k borrows more: faint spaxels gain accuracy, but\n'
            'errors become correlated between neighbours and fine structure is blurred.\n'
            'Originals are kept (columns *_ordinary); Revert restores them exactly.\n'
            'Run Rectify first if you use both.')
        lay.addWidget(info)
        row = QHBoxLayout(); row.addWidget(QLabel('Neighbour weight k:'))
        kspin = QDoubleSpinBox(); kspin.setRange(0.0, 1.0); kspin.setDecimals(2); kspin.setSingleStep(0.05)
        kspin.setValue(float(df_fit['nbavg_k'].iloc[0]) if applied else 0.1)
        row.addWidget(kspin); lay.addLayout(row)
        boxes = {}
        for key, label, default in (('velocity', 'Velocity (and centroid)', True),
                                    ('sigma', 'σ (line width)', True),
                                    ('amplitude', 'Amplitude (blurs flux maps)', False)):
            cb = QCheckBox(label)
            cb.setChecked(default if not applied else key in str(df_fit['nbavg_params'].iloc[0]))
            boxes[key] = cb; lay.addWidget(cb)
        status = QLabel(f"Currently applied: k = {float(df_fit['nbavg_k'].iloc[0]):g} "
                        f"({df_fit['nbavg_params'].iloc[0]})" if applied else 'Currently: ordinary fits.')
        lay.addWidget(status)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText('Apply')
        revert_btn = bb.addButton('Revert to ordinary fits', QDialogButtonBox.ResetRole)
        revert_btn.setEnabled(applied)
        lay.addWidget(bb)
        bb.rejected.connect(dlg.reject)
        bb.accepted.connect(dlg.accept)
        result = {'action': None}
        revert_btn.clicked.connect(lambda: (result.update(action='revert'), dlg.accept()))
        if dlg.exec_() != QDialog.Accepted:
            return
        try:
            if result['action'] == 'revert':
                df_fit = hcna.revert(df_fit)
                msg = 'Neighbour average reverted: the ordinary fits are back.'
            else:
                params = tuple(k for k, cb in boxes.items() if cb.isChecked())
                if not params:
                    return
                df_fit = hcna.apply(df_fit, k=kspin.value(), params=params)
                fr = pd.to_numeric(df_fit['nbavg_self_frac'], errors='coerce')
                msg = (f'Neighbour average applied (k = {kspin.value():g}; {"+".join(params)}). '
                       f'Median share of each value from the spaxel itself: {np.nanmedian(fr):.0%}. '
                       'Re-open a parameter map to see it.')
        except Exception as e:
            QMessageBox.warning(self, 'Neighbour Average', f'Failed: {e}')
            return
        print(msg)
        QMessageBox.information(self, 'Neighbour Average', msg)

    def fix_fits(self):
        global df_fit
        from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                                     QComboBox, QDoubleSpinBox, QPushButton,
                                     QDialogButtonBox, QFrame, QMessageBox)

        vw = self.viewer_window
        # A Workbench tab (HyperCube_Workbench_SPEC.md Stage 3): one instance,
        # brought forward if already open; Rectify runs a pass and leaves it open.
        if vw.tool_host.bring_front('rectify'):
            return
        if len(df_fit) == 0:
            QMessageBox.information(self, 'Rectify Bad Fits',
                                    'No fitted spaxels found. Run Fit Cube first.')
            return

        from PyQt5.QtWidgets import QCheckBox

        # Every per-spaxel map the user can flag on (quality, line params, stellar).
        maps = self._rectify_available_maps()
        if not maps:
            QMessageBox.information(self, 'Rectify Bad Fits',
                                    'No maps found in the current fit.\n'
                                    'Re-run Fit Cube to generate them.')
            return

        # Operator options offered for every map. Tokens are consumed by
        # _rectify_flagged. The threshold itself is a signed number, so single-
        # sided '<'/'>' can target negative values directly (e.g. vel < −200).
        OPS = [('>',     '>'),
               ('<',     '<'),
               ('|·| >', 'abs>'),
               ('|·| <', 'abs<')]

        dlg = QDialog(self)
        dlg.setWindowTitle('Rectify Bad Fits')
        dlg.setMinimumWidth(ui_px(470))
        layout = QVBoxLayout(dlg)
        layout.setSpacing(10)
        layout.setContentsMargins(14, 14, 14, 14)

        # The "also re-fit failed spaxels" opt-in and the live count live below
        # the criteria table; a non-finite metric already fails every criterion,
        # so this only matters when no criterion is enabled.
        nonfinite_chk = QCheckBox("Also re-fit failed (non-finite) spaxels")
        nonfinite_chk.setChecked(True)

        # ── Separator ─────────────────────────────────────────────────────
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        layout.addWidget(sep)

        # ── What counts as a GOOD fit ────────────────────────────────────
        # This single table drives everything: a spaxel FAILING any ticked rule
        # is re-fit, and only a spaxel PASSING all of them may seed a repair or
        # be accepted as an improvement. One mechanism, so the spaxels being
        # repaired and the spaxels trusted to repair them can never disagree.
        good_hdr = QHBoxLayout()
        good_hdr.addWidget(QLabel('<b>A fit is bad when</b>'))
        mode_combo = QComboBox()
        mode_combo.addItem('any (OR)', hcq.FLAG_ANY)
        mode_combo.addItem('all (AND)', hcq.FLAG_ALL)
        # Size to the widest entry, or the long labels either side squeeze the
        # combo past its content width and Qt elides the text away to nothing.
        mode_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        _fm = QFontMetrics(mode_combo.font())
        mode_combo.setMinimumWidth(
            max(_fm.width(mode_combo.itemText(i)) for i in range(mode_combo.count()))
            + ui_px(44))
        mode_combo.setToolTip(
            'any — one tripped rule is enough (widest selection)\n'
            'all — every ticked rule must trip (narrowest selection)\n\n'
            'This changes WHICH SPAXELS ARE REPAIRED only. A spaxel must still\n'
            'pass every ticked rule to be trusted as a seed for its neighbours.')
        good_hdr.addWidget(mode_combo)
        good_hdr.addWidget(QLabel('<b>of these trip:</b>'))
        good_hdr.addStretch()
        reset_crit = QPushButton('Reset')
        reset_crit.setFixedWidth(ui_px(64))
        reset_crit.setToolTip('Restore the default criteria, operators and limits')
        good_hdr.addWidget(reset_crit)
        layout.addLayout(good_hdr)

        crit_cols = ['Use', 'Quality metric', 'Is bad when', 'Limit']
        crit_table = QtWidgets.QTableWidget(0, len(crit_cols))
        crit_table.setHorizontalHeaderLabels(crit_cols)
        crit_table.verticalHeader().setVisible(False)
        crit_table.horizontalHeader().setStretchLastSection(True)
        crit_table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        layout.addWidget(crit_table)

        _op_combos = {}

        def _row_specs():
            """One row per per-spaxel map the fit can offer: the six calibrated
            quality metrics first, then every fitted line parameter (amplitude,
            integrated flux, centroid, velocity, sigma) and the stellar
            kinematics. Defaults come from the map itself, so a velocity map
            arrives as |.| > 500 and an amplitude map as < (its median).

            `quality` marks the rows that describe how well the model fits, as
            opposed to what it fitted — only those may gate donors (see below).
            """
            specs, by_col = [], {c.column: c for c in hcq.default_criteria()}
            for m in maps:
                lbl = m['label']
                if lbl.startswith('Quality: '):
                    short = lbl[len('Quality: '):]
                    base = next((c for c in by_col.values() if c.label == short), None)
                    specs.append({'label': short, 'values': m['values'],
                                  'op': base.op if base else m['default_op'],
                                  'thr': base.threshold if base else m['default_thr'],
                                  'enabled': bool(base and base.enabled),
                                  'quality': True,
                                  'column': base.column if base else None})
                else:
                    specs.append({'label': lbl, 'values': m['values'],
                                  'op': m['default_op'], 'thr': m['default_thr'],
                                  'enabled': False, 'quality': False,
                                  'column': None})
            return specs

        _specs = _row_specs()   # mutated in place by _reload_maps (closures hold it)

        def _fill_criteria(state=None):
            """Populate the table. `state` is an optional {label: (enabled, op,
            thr)} mapping from a previous session; anything it does not mention
            keeps the map's own defaults."""
            crit_table.blockSignals(True)
            _op_combos.clear()
            crit_table.setRowCount(len(_specs))
            for r, sp in enumerate(_specs):
                en, op, thr = sp['enabled'], sp['op'], sp['thr']
                if state and sp['label'] in state:
                    en, op, thr = state[sp['label']]
                use = QtWidgets.QTableWidgetItem()
                use.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
                use.setCheckState(Qt.Checked if en else Qt.Unchecked)
                use.setData(Qt.UserRole, r)
                crit_table.setItem(r, 0, use)
                name = QtWidgets.QTableWidgetItem(sp['label'])
                name.setFlags(Qt.ItemIsEnabled)
                name.setToolTip('Fit-quality metric — can also gate which spaxels '
                                'may seed a repair.' if sp['quality'] else
                                'Fitted parameter — selects spaxels to re-fit only.')
                crit_table.setItem(r, 1, name)
                # Per-row operator, so the limit means what it says: a z-score
                # defaults to |·| > (both wings), a ratio to > , an amplitude to < .
                combo = QComboBox()
                for tok in hcq.OPS:
                    combo.addItem(hcq.OP_LABELS[tok], tok)
                idx = combo.findData(op)
                combo.setCurrentIndex(idx if idx >= 0 else 0)
                combo.currentIndexChanged.connect(lambda *_: _refresh_count())
                # resizeColumnsToContents ignores cell widgets, so size this one
                # explicitly or the operator column can clip it.
                _fmo = QFontMetrics(combo.font())
                combo.setMinimumWidth(
                    max(_fmo.width(combo.itemText(i)) for i in range(combo.count()))
                    + ui_px(40))
                crit_table.setCellWidget(r, 2, combo)
                _op_combos[r] = combo
                crit_table.setItem(r, 3, QtWidgets.QTableWidgetItem(f'{float(thr):g}'))
            crit_table.resizeColumnsToContents()
            crit_table.horizontalHeader().setStretchLastSection(True)
            # Many rows now (one per line per parameter), so cap the height and
            # let it scroll rather than pushing the buttons off screen.
            h = crit_table.horizontalHeader().height() + 2
            for r in range(crit_table.rowCount()):
                h += crit_table.rowHeight(r)
            crit_table.setMaximumHeight(ui_px(230))
            crit_table.setMinimumHeight(min(h + ui_px(6), ui_px(230)))
            crit_table.blockSignals(False)

        def _read_rows():
            """The table as [(spec, enabled, op, limit), ...]. An unusable limit
            is repaired in place to that row's default rather than silently
            disabling the rule."""
            out = []
            for r, sp in enumerate(_specs):
                item = crit_table.item(r, 0)
                if item is None:
                    continue
                combo = _op_combos.get(r)
                op = combo.currentData() if combo is not None else sp['op']
                thr = _safe_float(crit_table.item(r, 3).text()
                                  if crit_table.item(r, 3) else '')
                if (not np.isfinite(thr)) or (op in ('abs>', 'abs<') and thr < 0):
                    thr = float(sp['thr'])
                    crit_table.blockSignals(True)
                    crit_table.setItem(r, 3, QtWidgets.QTableWidgetItem(f'{thr:g}'))
                    crit_table.blockSignals(False)
                out.append((sp, item.checkState() == Qt.Checked, op, thr))
            return out

        def _read_criteria():
            """The QUALITY rows as a HyperCube_Quality criteria list.

            Only quality metrics go into this list, because it is what gates
            which spaxels may seed a repair and whether a re-fit improved
            anything. A fitted parameter says what the gas is doing, not whether
            the model describes it — a faint spaxel with a beautiful fit is a
            perfectly good donor, and excluding it because its flux is low would
            withhold exactly the neighbours a faint region needs.
            """
            out = []
            for sp, en, op, thr in _read_rows():
                if not sp['quality'] or not sp['column']:
                    continue
                base = next(c for c in hcq.default_criteria()
                            if c.column == sp['column'])
                out.append(hcq.replace(base, threshold=thr, op=op, enabled=en))
            return out

        # ── Live count of what will be re-fit ─────────────────────────────
        layout.addWidget(nonfinite_chk)
        preview = QLabel()
        preview.setWordWrap(True)
        layout.addWidget(preview)

        def _flagged_set():
            """Spaxels that will be re-fit.

            Every ticked row contributes, whether it is a quality metric or a
            fitted parameter, combined by the any/all selector: `any` unions the
            per-rule selections, `all` intersects them.
            """
            rows = [(sp, op, thr) for sp, en, op, thr in _read_rows() if en]
            mode = mode_combo.currentData()
            sel = None
            for sp, op, thr in rows:
                hit = self._rectify_flagged(sp['values'], op, thr)
                sel = hit if sel is None else (sel & hit if mode == hcq.FLAG_ALL
                                               else sel | hit)
            flagged = set() if sel is None else sel

            # A failed fit has no finite metrics, so no numeric rule selects it
            # (_rectify_flagged skips non-finite values). This switch is the only
            # way it gets repaired — or, unticked, explicitly left alone.
            per = df_fit.drop_duplicates(subset=['spaxel_x', 'spaxel_y'])
            failed, n_tot = set(), 0
            for _, rr in per.iterrows():
                try:
                    xy = (int(rr['spaxel_x']), int(rr['spaxel_y']))
                except (TypeError, ValueError):
                    continue
                n_tot += 1
                if not np.isfinite(_safe_float(rr.get('qa_core_cont_ratio'))):
                    failed.add(xy)
            flagged = (flagged | failed) if nonfinite_chk.isChecked() else (flagged - failed)

            # The repair loop skips anything below the SNR threshold, so count
            # only what it will actually re-fit. Spaxels that were never fitted
            # cannot appear here at all (they have no df_fit rows, so no map
            # lists them) — this catches the other case: a spaxel that WAS
            # fitted, before the user raised the SNR threshold.
            _sm = globals().get('snr_map', None)
            if _sm is not None and getattr(_sm, 'ndim', 0) == 2:
                flagged = {(x, y) for (x, y) in flagged
                           if 0 <= y < _sm.shape[0] and 0 <= x < _sm.shape[1]
                           and self._gate_allows(self.fit_gate(), x, y)}
            return flagged, n_tot, len(failed)

        def _refresh_count(*_):
            try:
                flagged, n_tot, n_nf = _flagged_set()
            except Exception as e:
                preview.setText(f'<i>could not evaluate: {e}</i>')
                return
            _join = ' AND ' if mode_combo.currentData() == hcq.FLAG_ALL else ' OR '
            rule = _join.join(
                f"{sp['label']} {hcq.OP_LABELS.get(op, op)} {thr:g}"
                for sp, en, op, thr in _read_rows() if en) or 'no rule ticked'
            if n_nf:
                tail = (f' incl. {n_nf} failed' if nonfinite_chk.isChecked()
                        else f', {n_nf} failed excluded')
            else:
                tail = ''
            preview.setText(
                f'<b>{len(flagged)}</b> of <b>{n_tot}</b> spaxels '
                f'({rule}{tail}) will be re-fit.')

        crit_table.itemChanged.connect(_refresh_count)
        nonfinite_chk.toggled.connect(_refresh_count)
        mode_combo.currentIndexChanged.connect(_refresh_count)

        # Reopen with whatever was used last, so a Rectify run can be tuned
        # across several passes without re-entering every setting.
        _remembered = getattr(self, '_rectify_settings', None)
        _fill_criteria((_remembered or {}).get('rows'))
        _refresh_count()

        # ── Repair strategy ───────────────────────────────────────────────
        strat = QGridLayout()
        strat.setContentsMargins(0, ui_px(4), 0, 0)
        k_spin = QtWidgets.QSpinBox(); k_spin.setRange(1, 24); k_spin.setValue(3)
        k_spin.setToolTip('How many good neighbours to try as independent seeds.\n'
                          'The first one that lands a good fit wins, so a higher\n'
                          'number costs nothing on easy spaxels.')
        rad_spin = QtWidgets.QSpinBox(); rad_spin.setRange(1, 999); rad_spin.setValue(3)
        rad_spin.setToolTip('How far to search for a good neighbour.\n'
                            'Radius 1 is the 8 immediate neighbours; growing\n'
                            'outward is what reaches the interior of a large\n'
                            'patch of bad spaxels.')
        pass_spin = QtWidgets.QSpinBox(); pass_spin.setRange(1, 20); pass_spin.setValue(5)
        pass_spin.setToolTip('Repaired spaxels become seeds for their own\n'
                             'neighbours, so repairs spread inward. Passes stop\n'
                             'early as soon as one rescues nothing.')
        strat.addWidget(QLabel('Seeds per spaxel:'), 0, 0)
        strat.addWidget(k_spin, 0, 1)
        strat.addWidget(QLabel('Max search radius:'), 0, 2)
        strat.addWidget(rad_spin, 0, 3)
        strat.addWidget(QLabel('Max passes:'), 0, 4)
        strat.addWidget(pass_spin, 0, 5)
        strat.setColumnStretch(6, 1)
        layout.addLayout(strat)

        never_worse_chk = QCheckBox('Never accept a fit worse than the one it replaces')
        never_worse_chk.setChecked(True)
        never_worse_chk.setToolTip('Keeps the existing fit as a candidate, so a '
                                   'pass can only improve a spaxel.')
        layout.addWidget(never_worse_chk)

        def _reset_criteria():
            _fill_criteria(None)
            _refresh_count()
        reset_crit.clicked.connect(_reset_criteria)

        # Restore the rest of last run's settings (the criteria table was
        # filled from it above; these widgets exist only now).
        if _remembered:
            k_spin.setValue(int(_remembered.get('seeds_k', k_spin.value())))
            rad_spin.setValue(int(_remembered.get('radius_cap', rad_spin.value())))
            pass_spin.setValue(int(_remembered.get('max_passes', pass_spin.value())))
            never_worse_chk.setChecked(bool(_remembered.get('never_worse', True)))
            nonfinite_chk.setChecked(bool(_remembered.get('nonfinite', True)))
            _mi = mode_combo.findData(_remembered.get('mode', hcq.FLAG_ANY))
            if _mi >= 0:
                mode_combo.setCurrentIndex(_mi)
            _refresh_count()

        # ── Help text ─────────────────────────────────────────────────────
        HELP = (
            "<b>Rectify Bad Fits</b> re-fits the spaxels you flag here, seeding "
            "each from the best good fits in its neighbourhood (and falling back "
            "to a small set of targeted restarts). Only the flagged spaxels "
            "change.<br><br>"
            "<b>any (OR) / all (AND).</b> With <i>any</i>, one tripped rule marks a spaxel "
            "for repair — the widest selection, and the complement of \"good\". "
            "With <i>all</i>, every ticked rule must trip, which narrows it to "
            "spaxels that are unambiguously broken on every count.<br><br>"
            "<b>This setting changes only which spaxels are repaired.</b> A "
            "spaxel must still pass <i>every</i> ticked rule to be trusted as a "
            "seed for its neighbours or accepted as an improvement — loosening "
            "what gets repaired must not loosen what does the repairing. With "
            "<i>all</i> there is therefore a middle band, failing some rules but "
            "not all, which is neither repaired nor used as a seed.<br><br>"
            "<b>Seeds per spaxel.</b> Each of the best <i>K</i> good neighbours "
            "is tried as an independent starting point and the best result is "
            "kept. The search stops at the first seed that produces a good fit, "
            "so raising K only costs time on spaxels that are actually hard."
            "<br><br>"
            "<b>Max search radius.</b> Radius 1 is the 8 immediate neighbours. "
            "If none of them is good the search grows outward, which is what "
            "lets the middle of a large bad region get a real spatial starting "
            "point instead of the generic initial guess. Nearer neighbours are "
            "always preferred over better-scoring distant ones.<br><br>"
            "<b>Max passes.</b> A repaired spaxel immediately becomes a valid "
            "seed for its own neighbours, so repairs spread inward from the edge "
            "of a bad patch. Passes stop as soon as one rescues nothing.<br><br>"
            "<b>Never accept a worse fit.</b> The existing fit competes as a "
            "candidate, so a Rectify run can only improve a spaxel. Leave this "
            "on unless you are deliberately forcing a re-fit.<br><br>"
            "<b>Operator &amp; limit.</b> Each metric carries its own operator, "
            "so the number you type means what it says:<br>"
            "&nbsp;&nbsp;<b>&gt; T</b> — bad when the value is above T<br>"
            "&nbsp;&nbsp;<b>&lt; T</b> — bad when below T (T may be negative)<br>"
            "&nbsp;&nbsp;<b>|·| &gt; T</b> — bad when the magnitude exceeds T "
            "(both wings — the right choice for the signed z-scores)<br>"
            "&nbsp;&nbsp;<b>|·| &lt; T</b> — bad when the magnitude is below T<br>"
            "The count underneath updates as you change anything.<br><br>"
            "<b>Suggested limits.</b> <i>Core / continuum ratio</i> (≈1 good, "
            "≫1 = missed line profile) &gt; 2 is the recommended default; "
            "<i>signed residual (z)</i> and <i>runs (z)</i> are z-scores, so "
            "|·| &gt; 3; <i>reduced χ²</i> (continuum / native) catch gross "
            "failures at &gt; 5, and the weighted χ² sits near 1 for a good fit "
            "with a correct noise model, so &gt; 3.<br><br>"
            "<b>How the score is built.</b> Each metric is rescaled so that its "
            "limit is exactly 1.0 — for the &gt; forms, measured from the "
            "metric's ideal value (1 for the ratios and reduced χ², 0 for the "
            "z-scores). A fit is good only if <i>every</i> ticked metric stays "
            "at or below 1; the mean across them ranks fits against each other, "
            "which is what picks the best neighbour and decides whether a "
            "re-fit improved anything.<br><br>"
            "those too (recommended when flagging on a quality metric)."
        )

        # ── Button row ────────────────────────────────────────────────────
        btn_row = QHBoxLayout()
        help_btn = QPushButton('?')
        help_btn.setFixedWidth(ui_px(28))
        help_btn.setToolTip('Explain the metrics, operators and limits')
        help_btn.clicked.connect(lambda: self._show_scrollable_help(
            dlg, 'Rectify — Help', HELP))
        btn_row.addWidget(help_btn)
        btn_row.addStretch()
        run_btn = QPushButton('Rectify')
        run_btn.setDefault(True)
        close_btn = QPushButton('Close')
        close_btn.clicked.connect(dlg.reject)
        btn_row.addWidget(run_btn)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)
        run_status = QLabel('')
        run_status.setWordWrap(True)
        layout.addWidget(run_status)

        def _remember():
            self._rectify_settings = {
                # Keyed by row label, so a saved setting still lands on the
                # right row if the model's lines change between openings.
                'rows': {sp['label']: (en, op, thr)
                         for sp, en, op, thr in _read_rows()},
                'seeds_k': k_spin.value(),
                'radius_cap': rad_spin.value(),
                'max_passes': pass_spin.value(),
                'never_worse': never_worse_chk.isChecked(),
                'nonfinite': nonfinite_chk.isChecked(),
                'mode': mode_combo.currentData(),
            }

        # Remember on Close too: closing the panel is not a reason to throw
        # away the limits the user just dialled in.
        dlg.finished.connect(lambda *_: _remember())

        # ── Stale rule ───────────────────────────────────────────────────
        # The rows hold each map's VALUES as of the last load. A Rectify pass,
        # a new Fit Cube, a loaded fit/session or another cube changes df_fit
        # underneath the open panel, so the maps are rebuilt (keeping the
        # user's ticks, operators and limits, which are keyed by row label).
        def _fit_sig():
            d = globals().get('df_fit')
            if not isinstance(d, pd.DataFrame) or len(d) == 0:
                return None
            col = next((c for c in ('qa_core_cont_ratio', 'rchisq_w', 'chisqr', 'amp_fit')
                        if c in d.columns), None)
            tot = (float(np.nansum(pd.to_numeric(d[col], errors='coerce').to_numpy()))
                   if col else 0.0)
            return (id(d), len(d), tot)
        state = {'sig': _fit_sig(), 'busy': False}

        def _reload_maps():
            new_maps = self._rectify_available_maps() if state['sig'] is not None else []
            if not new_maps:
                crit_table.setRowCount(0)
                _specs[:] = []
                preview.setText('<i>No fit to rectify — run Fit Cube (or load a fit).</i>')
                run_btn.setEnabled(False)
                return
            keep = {sp['label']: (en, op, thr) for sp, en, op, thr in _read_rows()}
            maps[:] = new_maps
            _specs[:] = _row_specs()
            _fill_criteria(keep or (getattr(self, '_rectify_settings', None) or {}).get('rows'))
            run_btn.setEnabled(not state['busy'])
            _refresh_count()

        def _check_stale():
            if not vw.tool_host.is_open('rectify'):
                stale_timer.stop()
                return
            if state['busy']:
                return
            sig = _fit_sig()
            if sig != state['sig']:
                state['sig'] = sig
                _reload_maps()
        stale_timer = QTimer(dlg)
        stale_timer.timeout.connect(_check_stale)

        def _run():
            if state['busy']:
                return
            _remember()
            criteria = _read_criteria()
            flagged, _n_tot, _n_nf = _flagged_set()
            if not flagged:
                run_status.setText('No spaxels are flagged by the current rules. Tick a '
                                   'metric, loosen a limit, or enable "Also re-fit failed '
                                   'spaxels".')
                return
            state['busy'] = True
            run_btn.setEnabled(False)
            run_status.setText(f'Re-fitting {len(flagged)} spaxels…')
            QApplication.processEvents()
            try:
                self.fit_cube(refit=True, bad_spaxels_override=flagged,
                              criteria=criteria,
                              seeds_k=k_spin.value(), radius_cap=rad_spin.value(),
                              max_passes=pass_spin.value(),
                              never_worse=never_worse_chk.isChecked())
                run_status.setText(f'✓ Rectify pass done on {len(flagged)} flagged spaxels. '
                                   'The criteria below now reflect the updated fit; '
                                   'run again to keep repairing.')
            except Exception as e:
                import traceback
                traceback.print_exc()
                run_status.setText(f'Rectify failed: {type(e).__name__}: {e}')
            finally:
                state['busy'] = False
                state['sig'] = _fit_sig()
                if vw.tool_host.is_open('rectify'):
                    _reload_maps()
                    # The user ran this from the Rectify tab: keep it in front
                    # (a finished fit otherwise brings Fit Parameters forward).
                    vw.tool_host.bring_front('rectify')
        run_btn.clicked.connect(_run)

        stale_timer.start(1000)
        vw.tool_host.adopt('rectify', dlg, 'Rectify Bad Fits')

    def _mask_keep_field(self, m, op, thresh):
        """Build (keep_field, mask_array) for the current map criterion.

        keep_field : float (ny, nx) — 1.0 where the spaxel SATISFIES the
                     criterion (kept), 0.0 in the criterion's domain otherwise,
                     NaN outside the domain. Used for the preview contour.
        mask_array : bool  (ny, nx) — True where the spaxel is masked OUT
                     (in the domain but does NOT satisfy the criterion).
        """
        ny, nx = int(FITS_DATA.shape[-2]), int(FITS_DATA.shape[-1])
        keep_field = np.full((ny, nx), np.nan)
        mask_array = np.zeros((ny, nx), dtype=bool)
        vals = m['values']
        keep = self._rectify_flagged(vals, op, thresh)  # spaxels satisfying
        for (x, y), v in vals.items():
            if not (0 <= y < ny and 0 <= x < nx):
                continue
            if (x, y) in keep:
                keep_field[y, x] = 1.0
            else:
                keep_field[y, x] = 0.0
                mask_array[y, x] = True  # in domain but fails → mask out
        return keep_field, mask_array


    # ── Self-sky subtraction (SPEC: HyperCube_SelfSky_SPEC.md, Stage 4) ──────
    def _selfsky_white_light(self):
        """Cached continuum image for the current cube."""
        key = id(SELFSKY_ORIG_CUBE if SELFSKY_ORIG_CUBE is not None else FITS_DATA)
        cache = getattr(self, '_selfsky_wl_cache', None)
        if cache is not None and cache[0] == key:
            return cache[1], cache[2]
        base = SELFSKY_ORIG_CUBE if SELFSKY_ORIG_CUBE is not None else FITS_DATA
        step = max(1, base.shape[0] // 400)     # ~400 planes is plenty for a median
        wl = hcss.white_light(base, step=step)
        live = hcss._live(base)
        self._selfsky_wl_cache = (key, wl, live)
        return wl, live

    def _selfsky_veto_from_map(self, values, op, thresh):
        """Boolean keep-mask from a {(x, y): value} map, matching Mask Spaxels.

        Reuses the operator semantics of `_mask_keep_field` so the two features
        cannot drift apart. Spaxels outside the map's domain (no fit there) are
        KEPT: a spaxel the fit never reached is not evidence of an object, and
        dropping it would shrink the sky pool for the wrong reason.
        """
        ny, nx = int(FITS_DATA.shape[-2]), int(FITS_DATA.shape[-1])
        field = np.full((ny, nx), np.nan)
        for (x, y), v in values.items():
            if 0 <= y < ny and 0 <= x < nx:
                field[y, x] = v
        keep = hcss.threshold_mask(field, op, thresh)
        return keep | ~np.isfinite(field)

    def open_selfsky_dialog(self):
        """Build a sky spectrum from the cube's own object-free spaxels and
        subtract it.

        For additive sky residuals only: a line the reduction left behind, which
        the fitter then finds in every spaxel. The driver case is a 6866 A
        residual sitting 2.1 A from [N II] 6548 and 2.5x brighter than it.

        This is a workaround. For KCWI/KCRM the root cause is upstream --
        SubtractSky scales the sky master by exposure time only and never fits
        the airglow amplitude -- and correcting it at reduction time is better
        for every downstream use.
        """
        from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                                     QComboBox, QDoubleSpinBox, QSpinBox,
                                     QPushButton, QFrame, QMessageBox, QGridLayout,
                                     QListWidget, QMenu, QInputDialog)

        vw = self.viewer_window
        if FITS_DATA is None or np.ndim(FITS_DATA) != 3:
            QMessageBox.information(self, 'Self-Sky', 'Open a cube first.')
            return
        if vw.tool_host.bring_front('selfsky'):
            return

        wl, live = self._selfsky_white_light()
        n_live = max(int(live.sum()), 1)

        # Modeless AND always-on-top: the user needs the main window live to move
        # the C window / pick channels while this is open, but the panel must not
        # disappear behind it. Qt.Tool floats above the application's own windows
        # without the global always-on-top of WindowStaysOnTopHint.
        dlg = QDialog(self)
        dlg.setWindowFlags(Qt.Tool | Qt.WindowStaysOnTopHint |
                           Qt.CustomizeWindowHint | Qt.WindowTitleHint |
                           Qt.WindowCloseButtonHint)
        dlg.setModal(False)
        dlg.setAttribute(Qt.WA_ShowWithoutActivating, True)
        dlg.setWindowTitle('Self-Sky Subtraction')
        dlg.setMinimumWidth(ui_px(700))
        lay = QVBoxLayout(dlg)

        blurb = QLabel(
            'Builds a sky spectrum from spaxels you mark as object-free and subtracts it.\n'
            'For ADDITIVE residuals only — a sky line the reduction left behind. An artifact\n'
            'that scales with the continuum (scattered light, flat-field) is a different bug.')
        blurb.setStyleSheet(f'color: gray; {ui_font_css("small")}')
        lay.addWidget(blurb)

        # ── protected region (SPEC 2.5) ─────────────────────────────────────
        prow = QGridLayout()
        # The guard must NOT auto-fill from the live C window. Doing so made the
        # tool reject the user's own workflow: open the dialog, add a channel-map
        # veto from the C window that is still set, and the veto is refused for
        # overlapping a "protected region" that was just copied from it. The
        # guard starts EMPTY (zero width = off) and is armed deliberately.
        prow.addWidget(QLabel('Artifact wavelengths:'), 0, 0)
        p0 = QDoubleSpinBox(); p1 = QDoubleSpinBox()
        for sb_ in (p0, p1):
            sb_.setDecimals(2); sb_.setRange(0.0, 1e6); sb_.setSingleStep(0.5)
            sb_.setValue(0.0)
        b_setprot = QPushButton('← set from C window')
        b_clrprot = QPushButton('Clear')
        prow.addWidget(p0, 0, 1); prow.addWidget(QLabel('–'), 0, 2); prow.addWidget(p1, 0, 3)
        prow.addWidget(b_setprot, 0, 4); prow.addWidget(b_clrprot, 0, 5)
        hint = QLabel('Optional. Set this to where the ARTIFACT is, then a veto built on '
                      'those same\nwavelengths is refused as circular. Leave at 0 to disable '
                      'the check.')
        hint.setStyleSheet(f'color: gray; {ui_font_css("small")}')
        prow.addWidget(hint, 1, 0, 1, 6)
        lay.addLayout(prow)

        # ── veto stack ──────────────────────────────────────────────────────
        lay.addWidget(QLabel('Sky region — spaxels surviving EVERY veto:'))
        vlist = QListWidget(); vlist.setMinimumHeight(ui_px(110))
        lay.addWidget(vlist)

        vrow = QHBoxLayout()
        b_add = QPushButton('Add veto ▾')
        b_del = QPushButton('Remove')
        vrow.addWidget(b_add); vrow.addWidget(b_del); vrow.addStretch()
        lay.addLayout(vrow)

        vetoes = []          # list of dicts: {label, mask}

        # ── statistic / mode ────────────────────────────────────────────────
        row = QHBoxLayout()
        row.addWidget(QLabel('Statistic:'))
        stat = QComboBox(); stat.addItems(list(hcss.STATISTIC_NAMES))
        stat.setToolTip('Median by default. A mean is deliberately unavailable:\n'
                        'the median is what keeps an imperfect mask harmless.')
        row.addWidget(stat)
        row.addSpacing(ui_px(12))
        row.addWidget(QLabel('Mode:'))
        mode = QComboBox(); mode.addItems(['global', 'per-column'])
        mode.setToolTip('per-column tracks an across-slice gradient in the residual\n'
                        '(the DRP models sky per slice), at the cost of a smaller\n'
                        'pool per block.')
        row.addWidget(mode)
        nblk = QSpinBox(); nblk.setRange(2, 32); nblk.setValue(hcss.DEFAULT_COL_BLOCKS)
        nblk.setPrefix('blocks '); nblk.setEnabled(False)
        row.addWidget(nblk); row.addStretch()
        lay.addLayout(row)
        mode.currentTextChanged.connect(lambda t: nblk.setEnabled(t == 'per-column'))

        count = QLabel(''); count.setStyleSheet('font-weight: bold;')
        lay.addWidget(count)

        sep = QFrame(); sep.setFrameShape(QFrame.HLine); lay.addWidget(sep)

        btns = QHBoxLayout()
        b_prev = QPushButton('Preview region')
        b_apply = QPushButton('Apply')
        b_revert = QPushButton('Revert')
        b_export = QPushButton('Export sky…')
        b_close = QPushButton('Close')
        for b in (b_prev, b_apply, b_revert, b_export, b_close):
            btns.addWidget(b)
        lay.addLayout(btns)

        # Writing the correction into the cube file, like "Update cube WCS from
        # alignment": the original arrays go to <cube>_preSelfSky.fits first, and
        # Restore puts them back exactly.
        file_btns = QHBoxLayout()
        b_write = QPushButton('💾 Write to FITS…')
        b_write.setToolTip('Write the applied sky subtraction (and the error cube\'s added '
                           'sky variance) into the FITS file. The original arrays are '
                           'saved to <cube>_preSelfSky.fits first.')
        b_restore = QPushButton('↩ Restore original FITS…')
        b_restore.setToolTip('Put the original arrays back from <cube>_preSelfSky.fits '
                             '(verified, then the backup is deleted).')
        file_btns.addWidget(b_write)
        file_btns.addWidget(b_restore)
        file_btns.addStretch()
        lay.addLayout(file_btns)

        def _protected():
            lo, hi = sorted((p0.value(), p1.value()))
            return None if hi - lo <= 0 else (lo, hi)

        def _set_protected_from_c():
            w0 = getattr(vw, '_chanmap_wav0', None)
            w1 = getattr(vw, '_chanmap_wav1', None)
            if w0 is None or w1 is None:
                QMessageBox.information(
                    self, 'Self-Sky',
                    'No channel map is set. Hold C and drag across the artifact in '
                    'the spectrum, then press this again.')
                return
            lo, hi = sorted((float(w0), float(w1)))
            p0.setValue(lo); p1.setValue(hi)

        def _clear_protected():
            p0.setValue(0.0); p1.setValue(0.0)

        b_setprot.clicked.connect(_set_protected_from_c)
        b_clrprot.clicked.connect(_clear_protected)

        def _combined():
            if not vetoes:
                return None
            return hcss.combine_masks(*[v['mask'] for v in vetoes])

        def _refresh(*_):
            vlist.clear()
            for v in vetoes:
                vlist.addItem(f"{v['label']}   →  keeps {int(v['mask'].sum())}")
            m = _combined()
            nsel = 0 if m is None else int(m.sum())
            ok = nsel >= hcss.DEFAULT_MIN_SPAXELS
            if m is None:
                count.setText('No vetoes yet — add at least one.')
            else:
                count.setText(f'{nsel} spaxels survive all {len(vetoes)} veto(es) '
                              f'({100.0 * nsel / n_live:.0f}% of live)'
                              + ('' if ok else f'  — below the floor of '
                                               f'{hcss.DEFAULT_MIN_SPAXELS}, Apply disabled'))
            count.setStyleSheet('font-weight: bold; color: %s'
                                % ('#2e7d32' if ok else '#c62828'))
            b_apply.setEnabled(ok)
            b_del.setEnabled(bool(vetoes))

        # ── veto builders ───────────────────────────────────────────────────
        def _add_faintest():
            pct, ok = QInputDialog.getDouble(dlg, 'Faintest N%',
                                             'Keep the faintest N% by white light:',
                                             60.0, 1.0, 99.0, 0)
            if not ok:
                return
            vetoes.append({'label': f'faintest {pct:.0f}% white light',
                           'mask': hcss.faintest_fraction_mask(wl, pct / 100.0, live=live)})
            _refresh()

        def _add_wl_threshold():
            finite = wl[live & np.isfinite(wl)]
            default = float(np.percentile(finite, 60)) if finite.size else 0.0
            val, ok = QInputDialog.getDouble(dlg, 'White light below',
                                             'Keep spaxels with white light <',
                                             default, -1e9, 1e9, 6)
            if not ok:
                return
            vetoes.append({'label': f'white light < {val:.6g}',
                           'mask': hcss.threshold_mask(wl, '<', val, live=live)})
            _refresh()

        def _add_channel_map():
            """Veto on the current C window minus the locked X/V sidebands."""
            w0 = getattr(vw, '_chanmap_wav0', None)
            w1 = getattr(vw, '_chanmap_wav1', None)
            if w0 is None or w1 is None:
                QMessageBox.information(
                    self, 'Self-Sky',
                    'No channel map is defined. Hold C and drag across a galaxy or '
                    'outflow line in the spectrum first (lock X/V windows either '
                    'side for continuum subtraction), then add the veto.')
                return
            try:
                hcss.check_veto_window((w0, w1), _protected())
            except hcss.VetoWindowOverlap as exc:
                QMessageBox.warning(
                    self, 'Self-Sky — circular veto',
                    str(exc) + '\n\nIf the artifact field above is wrong, clear it '
                               'or set it to the artifact rather than to this line.')
                return
            sidebands = []
            for _k, sm in getattr(vw, '_submap', {}).items():
                if sm.get('locked') and sm.get('span') is not None:
                    sidebands.append(vw._span_x_extent(sm['span']))
            try:
                # Always the pristine cube: a veto built on an already-corrected
                # cube would change meaning depending on what was applied first,
                # so the same clicks would not reproduce the same mask.
                _base = (SELFSKY_ORIG_CUBE if SELFSKY_ORIG_CUBE is not None
                         else FITS_DATA)
                cm = hcss.channel_map(_base, wavelengths, w0, w1, sidebands)
            except ValueError as exc:
                QMessageBox.warning(self, 'Self-Sky', str(exc)); return
            finite = cm[live & np.isfinite(cm)]
            default = float(np.percentile(finite, 70)) if finite.size else 0.0
            pcts = (np.percentile(finite, [50, 70, 90, 95]) if finite.size
                    else [0, 0, 0, 0])
            val, ok = QInputDialog.getDouble(
                dlg, 'Channel-map veto',
                f'Channel map {w0:.2f}–{w1:.2f} A'
                + (f' minus {len(sidebands)} sideband(s)'
                   if sidebands else '  (no X/V sidebands locked — carries continuum)')
                + f'\nmap percentiles:  p50 {pcts[0]:.4g}   p70 {pcts[1]:.4g}   '
                  f'p90 {pcts[2]:.4g}   p95 {pcts[3]:.4g}'
                + '\n\nKeep spaxels with map value <', default, -1e30, 1e30, 6)
            if not ok:
                return
            vetoes.append({'label': f'chanmap {w0:.1f}–{w1:.1f} < {val:.4g}',
                           'mask': hcss.threshold_mask(cm, '<', val, live=live)})
            _refresh()

        def _add_fit_map():
            """Veto on any fitted line / quality map (the Mask Spaxels sources)."""
            maps = self._rectify_available_maps()
            if not maps:
                QMessageBox.information(
                    self, 'Self-Sky',
                    'No fit maps yet. Fit the cube first, or use a channel-map veto.')
                return
            labels = [m['label'] for m in maps]
            lab, ok = QInputDialog.getItem(dlg, 'Fit-map veto', 'Map:', labels, 0, False)
            if not ok:
                return
            m = maps[labels.index(lab)]
            ops = ['<', '>', 'abs<', 'abs>']
            op, ok = QInputDialog.getItem(dlg, 'Fit-map veto', 'Keep spaxels where value',
                                          ops, ops.index(m.get('default_op', '<'))
                                          if m.get('default_op') in ops else 0, False)
            if not ok:
                return
            val, ok = QInputDialog.getDouble(dlg, 'Fit-map veto', f'{lab}  {op}',
                                             float(m.get('default_thr', 0.0)),
                                             -1e30, 1e30, 6)
            if not ok:
                return
            vetoes.append({'label': f'{lab} {op} {val:.4g}',
                           'mask': self._selfsky_veto_from_map(m['values'], op, val)})
            _refresh()

        def _add_menu():
            menu = QMenu(dlg)
            menu.addAction('Faintest N% by white light', _add_faintest)
            menu.addAction('White light below value…', _add_wl_threshold)
            menu.addSeparator()
            menu.addAction('Channel map (current C window)…', _add_channel_map)
            menu.addAction('Fitted line / quality map…', _add_fit_map)
            menu.exec_(b_add.mapToGlobal(b_add.rect().bottomLeft()))

        def _remove():
            i = vlist.currentRow()
            if 0 <= i < len(vetoes):
                vetoes.pop(i); _refresh()

        def _preview():
            m = _combined()
            if m is None:
                QMessageBox.information(self, 'Self-Sky', 'Add a veto first.'); return
            vw.show_sky_region_preview(np.where(live, m.astype(float), np.nan))

        def _apply():
            if SELFSKY_IN_FILE is not None:
                QMessageBox.warning(
                    self, 'Self-Sky',
                    'This FITS file already has a self-sky subtraction written into it '
                    f"({SELFSKY_IN_FILE.get('HCSKYDAT', '')}). Applying another would "
                    'subtract the sky twice.\n\nUse "Restore original FITS" first.')
                return
            m = _combined()
            if m is None:
                return
            base = SELFSKY_ORIG_CUBE if SELFSKY_ORIG_CUBE is not None else FITS_DATA
            base_sig = SELFSKY_ORIG_SIGMA if SELFSKY_ORIG_CUBE is not None else ERROR_CUBE
            try:
                res = hcss.build_sky(base, m,
                                     statistic=stat.currentText(),
                                     mode=mode.currentText(),
                                     n_col_blocks=nblk.value(),
                                     mask_sources=tuple(v['label'] for v in vetoes),
                                     wav_guard=_protected())
            except hcss.SkyPoolTooSmall as exc:
                QMessageBox.warning(self, 'Self-Sky', str(exc)); return
            corrected = hcss.apply_sky(base, res)
            sigma = hcss.propagate_sky_variance(base_sig, res, np.shape(base))
            info = {'selfsky_applied': True,
                    'selfsky_statistic': res.statistic,
                    'selfsky_mode': res.mode,
                    'selfsky_n_mask': res.n_mask,
                    'selfsky_sources': ' AND '.join(res.mask_sources),
                    'selfsky_fallback_cols': len(res.fallback_cols)}
            apply_selfsky(corrected, sigma, res, m, info)
            vw.fits_data = corrected
            vw.clear_mask_preview()
            vw.redraw_current_image()
            self._selfsky_sync_title()
            msg = res.describe()
            if res.fallback_cols:
                msg += (f'\n{len(res.fallback_cols)} column block(s) had too few '
                        f'spaxels and fell back to the global sky.')
            QMessageBox.information(self, 'Self-Sky', 'Applied.\n\n' + msg)
            _refresh_buttons()

        def _revert():
            if not revert_selfsky():
                QMessageBox.information(self, 'Self-Sky', 'No correction is active.')
                return
            vw.fits_data = FITS_DATA
            vw.clear_mask_preview()
            vw.redraw_current_image()
            self._selfsky_sync_title()
            _refresh_buttons()

        def _export():
            if not selfsky_active():
                QMessageBox.information(self, 'Self-Sky', 'Apply a correction first.')
                return
            path, _sel = QFileDialog.getSaveFileName(
                self, 'Export sky spectrum', '', 'CSV (*.csv);;All Files (*)')
            if not path:
                return
            if not path.endswith('.csv'):
                path += '.csv'
            res = SELFSKY_RESULT
            with open(path, 'w', newline='') as fh:
                w_ = csv.writer(fh)
                w_.writerow(['# HyperCube self-sky spectrum'])
                for k, v in SELFSKY_INFO.items():
                    w_.writerow([f'# {k}', v])
                w_.writerow(['# flux unit', flux_unit_str()])
                w_.writerow([])
                if res.mode == 'global':
                    w_.writerow(['wavelength_A', 'sky_flux', 'sky_sigma'])
                    for i, lam in enumerate(wavelengths):
                        w_.writerow([lam, res.sky[i], float(np.sqrt(res.sky_var[i]))])
                else:
                    w_.writerow(['wavelength_A']
                                + [f'block{b}_flux' for b in range(res.sky.shape[1])])
                    for i, lam in enumerate(wavelengths):
                        w_.writerow([lam] + list(res.sky[i]))
            QMessageBox.information(self, 'Self-Sky', f'Wrote {path}')

        def _cube_path():
            p = getattr(vw, 'fits_path', None)
            return p if p and os.path.exists(p) else None

        def _write_fits():
            path = _cube_path()
            if not selfsky_active():
                QMessageBox.information(self, 'Self-Sky', 'Apply a correction first.')
                return
            if path is None:
                QMessageBox.information(self, 'Self-Sky', 'No cube file on disk to write to.')
                return
            sci_ext = int(getattr(vw, 'fits_ext', 0))
            err = None
            e_path, e_ext = ERROR_INFO.get('path'), ERROR_INFO.get('ext')
            if (ERROR_CUBE is not None and SELFSKY_ORIG_SIGMA is not None
                    and e_path and e_ext is not None and os.path.exists(e_path)):
                err = dict(path=e_path, ext=int(e_ext),
                           kind=ERROR_INFO.get('kind') or HyperCube_Noise.KIND_SIGMA,
                           corrected=ERROR_CUBE, pristine=SELFSKY_ORIG_SIGMA)
            backup = hcss.sky_backup_path(path)
            gb = (np.asarray(FITS_DATA).nbytes
                  + (np.asarray(ERROR_CUBE).nbytes if err else 0)) / 1e9
            err_line = (f"\n• The error cube ({os.path.basename(err['path'])} ext {err['ext']}, "
                        f"{err['kind']}) gets the sky estimate's variance added."
                        if err else '\n• No error cube on disk to update (empirical noise).')
            if QMessageBox.question(
                    self, 'Write self-sky to FITS',
                    f'Write the sky-subtracted spectra into\n{os.path.basename(path)} (ext {sci_ext})?'
                    f'{err_line}\n• First, the original arrays are copied to\n'
                    f'  {os.path.basename(backup)} (~{gb:.1f} GB).\n'
                    '• Only voxels the correction changed are rewritten.\n\n'
                    'Restore original FITS puts the file back exactly.',
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            try:
                fscale = float(np.float64(getattr(vw, 'fluxscalefactor', 1) or 1))
            except (TypeError, ValueError):
                fscale = 1.0
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                summary = hcss.write_sky_to_fits(
                    path, sci_ext, FITS_DATA, SELFSKY_ORIG_CUBE, fscale, error=err,
                    result=SELFSKY_RESULT, provenance=SELFSKY_INFO)
                record = hcss.file_sky_state(path, sci_ext) or {}
            except hcss.SkyFileError as exc:
                QApplication.restoreOverrideCursor()
                QMessageBox.warning(self, 'Self-Sky', str(exc))
                return
            except Exception as exc:
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, 'Self-Sky', f'Write failed: {exc}')
                return
            QApplication.restoreOverrideCursor()
            # Keep the in-memory header in step with the file.
            for h in (getattr(vw, 'fits_header', None), FITS_HEADER):
                if h is not None:
                    for k, v in record.items():
                        h[k] = v
            bake_selfsky_into_file_state(record)
            self._selfsky_sync_title()
            _refresh_buttons()
            QMessageBox.information(
                self, 'Self-Sky',
                f"Written: {summary['sci_voxels_changed']:,} data voxels"
                + (f", {summary['err_voxels_changed']:,} error voxels" if err else '')
                + f".\nBackup: {os.path.basename(summary['backup'])}")

        def _restore_fits():
            global FITS_DATA
            path = _cube_path()
            if path is None or not os.path.exists(hcss.sky_backup_path(path)):
                QMessageBox.information(self, 'Self-Sky', 'No self-sky backup found for this cube.')
                return
            if QMessageBox.question(
                    self, 'Restore original FITS',
                    f'Put the original arrays back into {os.path.basename(path)} from\n'
                    f'{os.path.basename(hcss.sky_backup_path(path))}?\n\n'
                    'The restore is verified before the backup is deleted.',
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            if selfsky_active():
                revert_selfsky()          # an in-memory correction on top would be stale
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                out = hcss.restore_sky_from_backup(path)
            except Exception as exc:
                QApplication.restoreOverrideCursor()
                QMessageBox.critical(self, 'Self-Sky', f'Restore failed: {exc}')
                return
            try:
                fscale = float(np.float64(getattr(vw, 'fluxscalefactor', 1) or 1))
            except (TypeError, ValueError):
                fscale = 1.0
            original = out['original']
            FITS_DATA = original * fscale if fscale != 1.0 else original
            vw.fits_data = FITS_DATA
            for h in (getattr(vw, 'fits_header', None), FITS_HEADER):
                if h is not None:
                    for k in hcss.SKY_KEYS:
                        if k in h:
                            del h[k]
            sync_selfsky_file_state(FITS_HEADER)
            if out['error_restored'] and ERROR_INFO.get('path'):
                try:
                    vw.apply_error_cube_spec({k: ERROR_INFO.get(k)
                                              for k in ('mode', 'path', 'ext', 'kind', 'label')})
                except Exception as exc:
                    print(f'Self-Sky restore: error cube could not be reloaded ({exc}).')
            invalidate_snr_cache('self-sky restored from backup')
            QApplication.restoreOverrideCursor()
            vw.clear_mask_preview()
            vw.redraw_current_image()
            self._selfsky_sync_title()
            _refresh_buttons()
            QMessageBox.information(self, 'Self-Sky', 'Original FITS restored and verified; '
                                                      'backup deleted.')

        def _refresh_buttons():
            b_revert.setEnabled(selfsky_active())
            b_export.setEnabled(selfsky_active())
            path = _cube_path()
            b_write.setEnabled(selfsky_active() and SELFSKY_IN_FILE is None and path is not None)
            b_restore.setEnabled(path is not None and os.path.exists(hcss.sky_backup_path(path)))

        b_write.clicked.connect(_write_fits)
        b_restore.clicked.connect(_restore_fits)
        b_add.clicked.connect(_add_menu)
        b_del.clicked.connect(_remove)
        b_prev.clicked.connect(_preview)
        b_apply.clicked.connect(_apply)
        b_revert.clicked.connect(_revert)
        b_export.clicked.connect(_export)
        b_close.clicked.connect(dlg.close)

        _refresh(); _refresh_buttons()
        vw.tool_host.adopt('selfsky', dlg, 'Self-Sky')

    def _selfsky_sync_title(self):
        """Keep the active correction visible — a corrected cube must never look
        like an uncorrected one."""
        vw = self.viewer_window
        base = getattr(vw, '_base_window_title', None)
        if base is None:
            base = vw.windowTitle()
            vw._base_window_title = base
        suffix = ('  [self-sky subtracted]' if selfsky_active() else
                  '  [self-sky in FITS]' if SELFSKY_IN_FILE is not None else '')
        vw.setWindowTitle(base + suffix)

    CHANMAP_MASK_LABEL = 'C-region (channel map)'

    def _chanmap_mask_source(self):
        """A `_rectify_available_maps`-shaped entry for the current C window.

        Built fresh on every call, never cached: the dialog is modeless, so the
        user is expected to move the C window and re-lock X/V sidebands while it
        is open, and a cached map would silently mask on a stale selection.

        Returns None (with a reason) when no C window is set.
        """
        vw = self.viewer_window
        w0 = getattr(vw, '_chanmap_wav0', None)
        w1 = getattr(vw, '_chanmap_wav1', None)
        if w0 is None or w1 is None or wavelengths is None or FITS_DATA is None:
            return None, ('No channel map is set. Hold C and drag across a line '
                          'in the spectrum (lock X/V windows either side for '
                          'continuum subtraction), then re-select this option.')
        sidebands = []
        for _k, sm in getattr(vw, '_submap', {}).items():
            if sm.get('locked') and sm.get('span') is not None:
                try:
                    sidebands.append(vw._span_x_extent(sm['span']))
                except Exception:
                    pass
        try:
            cm = hcss.channel_map(FITS_DATA, wavelengths, w0, w1, sidebands)
        except Exception as e:
            return None, f'Channel map failed: {type(e).__name__}: {e}'
        live = hcss._live(FITS_DATA)
        vals = {}
        ny, nx = cm.shape
        for y in range(ny):
            for x in range(nx):
                if live[y, x] and np.isfinite(cm[y, x]):
                    vals[(x, y)] = float(cm[y, x])
        if not vals:
            return None, 'The channel map has no valid spaxels.'
        arr = np.fromiter(vals.values(), dtype=float)
        # Spell the separators out: '6873.36-6906.98 A-2 sideband(s)' reads as
        # though the sidebands were being subtracted from a wavelength.
        sb_txt = (f', {len(sidebands)} sideband(s)' if sidebands
                  else ', no sidebands (carries continuum)')
        return {'label': f'{self.CHANMAP_MASK_LABEL}  '
                         f'[{w0:.2f} to {w1:.2f} A{sb_txt}]',
                'values': vals,
                'signed': True,
                'default_op': '>',
                'default_thr': float(np.percentile(arr, 70))}, None

    def fit_gate(self):
        """(ny, nx) bool — spaxels the cube fit is allowed to touch, or None.

        TWO independent gates, ANDed:

        * the S/N threshold (`snr_map >= snr_value`) — the pre-fit gate set from
          a line's S/N button in the Spectral Region tab;
        * the spaxel mask from **Mask Spaxels** — whatever the user has masked
          out is not fitted either.

        The second is a deliberate change of meaning: the mask used to be
        display-only. Fitting spaxels the user has explicitly hidden wastes the
        expensive part of the run on data they have already rejected, and then
        writes fit rows for them. Anything masked is now out of scope for the
        fit as well.

        Both arrays are (ny, nx) — `_mask_keep_field` builds its mask from
        `FITS_DATA.shape[-2:]` and `compute_snr_map` returns the same shape, so
        they align without transposing.
        """
        gate = None
        smap = globals().get('snr_map', None)
        if smap is not None:
            try:
                gate = np.asarray(smap) >= snr_value
            except Exception:
                gate = None
        sm = getattr(self.viewer_window, '_spaxel_mask', None)
        if sm is not None:
            try:
                keep = ~np.asarray(sm, dtype=bool)   # _spaxel_mask: True = hidden
                gate = keep if gate is None else (gate & keep)
            except Exception:
                pass
        return gate

    def _gate_allows(self, gate, i, j):
        """Is spaxel (x=i, y=j) fittable under `gate`? True when ungated."""
        if gate is None:
            return True
        try:
            return bool(gate[j, i])
        except Exception:
            return True

    def _snr_mask_lines(self):
        """[(row_index, label, centroid)] for every line in the model."""
        out = []
        if df is None or not len(df):
            return out
        try:
            cens = pd.to_numeric(df['Centroid_0'], errors='coerce')
        except Exception:
            return out
        names = df['Line_Name'].astype(str) if 'Line_Name' in df.columns else None
        regs = df['region_ID'].astype(str) if 'region_ID' in df.columns else None
        for i, c in enumerate(cens):
            if not np.isfinite(c):
                continue
            nm = names.iloc[i] if names is not None else f'line {i}'
            rg = f'  (r{regs.iloc[i]})' if regs is not None else ''
            out.append((i, f'{nm}{rg}', float(c)))
        return out

    def _snr_per_line_maps(self, centroids):
        """Per-line S/N maps for the given centroids, from the permanent per-line
        cache (`snr_line_map`): each line is computed once, ever, per cube state."""
        vw = self.viewer_window
        path = getattr(vw, 'fits_path', None)
        try:
            fscale = float(np.float64(getattr(vw, 'fluxscalefactor', 1) or 1))
        except (TypeError, ValueError):
            fscale = 1.0
        return [snr_line_map(c, path, fscale)[0] for c in centroids]

    def mask_spaxels(self):
        """Two-tab spatial mask over the cube: keep spaxels that satisfy a
        criterion, hide the rest, and exclude the rest from cube fits.

        Tab 1 "Map criterion" — any single fitted line / quality / stellar map,
        or the live C-region channel map, with one operator and one value.
        Tab 2 "S/N" — per-line emission-line S/N, each line with its own
        threshold, combined with any/all.

        S/N lives ONLY in tab 2. Offering it in tab 1 as well would give two
        routes to the same cut, one of which cannot express per-line thresholds
        — which is how the old per-line SNR buttons became confusing.

        Preview hatches the masked-out region in red; Accept applies; Unmask
        clears the mask and the S/N gate together.
        """
        from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel,
                                     QComboBox, QDoubleSpinBox, QPushButton,
                                     QFrame, QMessageBox, QTabWidget, QWidget,
                                     QListWidget, QListWidgetItem, QRadioButton,
                                     QButtonGroup, QTableWidget, QTableWidgetItem,
                                     QHeaderView, QAbstractItemView)

        vw = self.viewer_window
        if vw.tool_host.bring_front('mask'):
            return

        maps = self._rectify_available_maps()
        # The channel map needs no fit, so it is offered even when nothing has
        # been fitted yet — that is the whole point of having it here.
        # S/N deliberately does NOT appear here — it lives in the S/N tab,
        # which offers per-line thresholds and an any/all combiner that a single
        # map + operator + value cannot express. Two routes to the same cut, one
        # of them strictly weaker, is how the old per-line SNR buttons became
        # confusing in the first place.
        maps = list(maps) + [{'label': self.CHANMAP_MASK_LABEL, 'values': {},
                              'signed': True, 'default_op': '>',
                              'default_thr': 0.0, '_chanmap': True}]
        if FITS_DATA is None:
            QMessageBox.information(self, 'Mask Spaxels', 'Open a cube first.')
            return

        OPS = [('>',     '>'),
               ('<',     '<'),
               ('|·| >', 'abs>'),
               ('|·| <', 'abs<')]

        dlg = QDialog(self)
        # Modeless and floating: the user needs the main window live to move the
        # C window, re-lock X/V sidebands and read fluxes off the map while this
        # is open. Qt.Tool floats above the app's own windows without the global
        # always-on-top of a bare WindowStaysOnTopHint.
        dlg.setWindowFlags(Qt.Tool | Qt.WindowStaysOnTopHint |
                           Qt.CustomizeWindowHint | Qt.WindowTitleHint |
                           Qt.WindowCloseButtonHint)
        dlg.setModal(False)
        dlg.setAttribute(Qt.WA_ShowWithoutActivating, True)
        dlg.setWindowTitle('Mask Spaxels')
        dlg.setMinimumWidth(ui_px(520))
        outer = QVBoxLayout(dlg)
        outer.setContentsMargins(10, 10, 10, 10)
        tabs = QTabWidget()
        outer.addWidget(tabs)

        map_tab = QWidget()
        layout = QVBoxLayout(map_tab)
        layout.setSpacing(10)
        layout.setContentsMargins(14, 14, 14, 14)
        tabs.addTab(map_tab, 'Map criterion')

        # ── Row: "Keep spaxels where: [map combo]" ────────────────────────
        map_row = QHBoxLayout()
        map_row.addWidget(QLabel('Keep spaxels where:'))
        map_combo = QComboBox()
        for m in maps:
            map_combo.addItem(m['label'])
        map_row.addWidget(map_combo, 1)
        layout.addLayout(map_row)

        # ── Row: "[op combo]  [threshold spin]" ───────────────────────────
        thresh_row = QHBoxLayout()
        op_combo = QComboBox()
        op_combo.setFixedWidth(ui_px(80))
        for disp, _tok in OPS:
            op_combo.addItem(disp)
        thresh_row.addWidget(op_combo)
        spin = QDoubleSpinBox()
        # Range/precision are set per map by _tune_spin_for(); these are only
        # placeholders. A fixed 3 decimals silently truncated every faint map:
        # a channel-map threshold of -0.015317 became -0.015, and line-amplitude
        # maps in 1e-16 cgs live at 1e-3 and below, where 3 decimals is one or
        # two significant figures.
        spin.setRange(-1e12, 1e12)
        spin.setDecimals(6)
        spin.setSingleStep(0.001)
        spin.setMinimumWidth(ui_px(150))
        thresh_row.addWidget(spin)
        thresh_row.addStretch()
        layout.addLayout(thresh_row)

        # ── Live count preview ────────────────────────────────────────────
        preview = QLabel()
        preview.setWordWrap(True)
        layout.addWidget(preview)

        def _tune_spin_for(m):
            """Match the threshold box's precision and step to this map's scale.

            One fixed precision cannot serve maps whose values span velocity in
            km/s (hundreds), reduced chi-square (order 1) and line amplitudes in
            1e-16 cgs (1e-3 and below). Decimals are chosen to resolve ~1e-5 of
            the map's own 1-99 percentile span, floored at the previous 3 so
            nothing loses precision relative to the old behaviour.
            """
            import math
            vals = np.fromiter(m['values'].values(), dtype=float) if m.get('values') else None
            if vals is None or vals.size == 0:
                return
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                return
            lo, hi = np.percentile(vals, [1, 99])
            span = float(hi - lo)
            if not np.isfinite(span) or span <= 0:
                span = float(np.max(np.abs(vals))) or 1.0
            dec = int(np.clip(5 - math.floor(math.log10(abs(span))), 3, 12))
            spin.blockSignals(True)
            spin.setDecimals(dec)
            spin.setSingleStep(max(abs(span) / 100.0, 10.0 ** (-dec)))
            lim = max(float(np.max(np.abs(vals))) * 10.0, 1e3)
            spin.setRange(-lim, lim)
            spin.blockSignals(False)

        def _current(announce=False):
            midx = map_combo.currentIndex()
            oidx = op_combo.currentIndex()
            if not (0 <= midx < len(maps)) or not (0 <= oidx < len(OPS)):
                return None
            m = maps[midx]
            if m.get('_chanmap'):
                live_m, why = self._chanmap_mask_source()
                if live_m is None:
                    if announce:
                        QMessageBox.information(self, 'Mask Spaxels', why)
                    else:
                        preview.setText(f'<i>{why}</i>')
                    return None
                return live_m, OPS[oidx][1]
            return m, OPS[oidx][1]

        def _refresh(*_):
            cur = _current()
            if cur is None:
                return
            m, op = cur
            vals = m['values']
            thresh = spin.value()
            keep = self._rectify_flagged(vals, op, thresh)
            n_keep = len(keep)
            n_mask = len(vals) - n_keep
            disp = {'>': f'> {thresh:g}', '<': f'< {thresh:g}',
                    'abs>': f'|·| > {thresh:g}', 'abs<': f'|·| < {thresh:g}'}[op]
            preview.setText(
                f"Keep <b>{n_keep}</b> (value {disp}); mask out <b>{n_mask}</b> "
                f"of <b>{len(vals)}</b> spaxels in this map."
            )

        def _on_map_changed(midx):
            if 0 <= midx < len(maps):
                m = maps[midx]
                if m.get('_chanmap'):
                    # Its default threshold depends on the CURRENT C window, so
                    # resolve it now rather than using the placeholder's 0.0.
                    live_m, _why = self._chanmap_mask_source()
                    if live_m is not None:
                        m = live_m
                _tune_spin_for(m)          # precision before the value is set
                tok_to_idx = {tok: i for i, (_d, tok) in enumerate(OPS)}
                op_combo.blockSignals(True)
                op_combo.setCurrentIndex(tok_to_idx.get(m['default_op'], 0))
                op_combo.blockSignals(False)
                spin.blockSignals(True)
                spin.setValue(float(m['default_thr']))
                spin.blockSignals(False)
            _refresh()

        map_combo.currentIndexChanged.connect(_on_map_changed)
        op_combo.currentIndexChanged.connect(_refresh)
        spin.valueChanged.connect(_refresh)
        _on_map_changed(0)

        # ── Separator ─────────────────────────────────────────────────────
        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        layout.addWidget(sep)

        HELP = (
            "<b>Mask Spaxels</b> hides spaxels on every displayed map so you can "
            "focus on the region you care about (e.g. only well-fit spaxels, or "
            "only a velocity range). Masked spaxels are also <b>excluded from "
            "cube fits</b> — fitting spaxels you have hidden would spend the "
            "expensive part of a run on data you already rejected.<br><br>"
            "<b>Keep spaxels where …</b> defines the criterion the kept spaxels "
            "<i>satisfy</i>; every other spaxel in that map is masked out. Pick "
            "any quality metric, emission-line parameter (amplitude, centroid, "
            "velocity, σ), or stellar map, then an operator and threshold — "
            "exactly as in Rectify.<br><br>"
            "<b>Masking on S/N?</b> That is the <b>S/N</b> tab, not this one: it "
            "gives each line its own threshold and an any/all combiner, which a "
            "single map and value here cannot express.<br><br>"
            "<b>Operators.</b> The threshold is signed:<br>"
            "&nbsp;&nbsp;<b>&gt; T</b> / <b>&lt; T</b> — keep values above / below T "
            "(T may be negative, e.g. keep <i>vel &gt; −300</i>)<br>"
            "&nbsp;&nbsp;<b>|·| &gt; T</b> / <b>|·| &lt; T</b> — keep by magnitude "
            "(e.g. keep <i>|vel| &lt; 300</i> to mask high-velocity outliers)<br><br>"
            "<b>C-region (channel map).</b> Masks on the band defined by the "
            "current <b>C</b> window minus any locked <b>X/V</b> sidebands — the "
            "same map the C key draws. It needs no fit, so it is available "
            "immediately, and it is re-read from the live selection every time, "
            "so you can move the C window with this dialog open and just press "
            "<i>Visualize</i> again.<br><br>"
            "<b>Buttons.</b> <i>Visualize</i> previews without applying: the "
            "masked-out region is hatched in red, with a cyan outline on the "
            "boundary. <i>Accept mask</i> "
            "applies it to the display. <i>Unmask</i> clears any active mask. "
            "<i>Cancel</i> closes and removes the preview, leaving any existing "
            "mask untouched.<br><br>"
            "Spaxels with no value in the chosen map (e.g. unfit) keep their "
            "current visibility."
        )

        # ══ Tab 2: S/N ═══════════════════════════════════════════════════
        snr_tab = QWidget()
        slay = QVBoxLayout(snr_tab)
        slay.setSpacing(8)
        slay.setContentsMargins(14, 14, 14, 14)
        tabs.addTab(snr_tab, 'S/N')

        snr_lines = self._snr_mask_lines()
        slay.addWidget(QLabel('Keep spaxels whose line S/N satisfies:'))

        # One threshold PER LINE: a single universal cut is wrong whenever the
        # lines differ in brightness, which is the normal case ([O III] 4959 is
        # a third of 5007 by atomic physics alone, so any cut that keeps 4959
        # is far too lax for 5007).
        line_tbl = QTableWidget(len(snr_lines), 3)
        line_tbl.setHorizontalHeaderLabels(['Line', '\u03bb (\u00c5)', 'S/N threshold'])
        line_tbl.verticalHeader().setVisible(False)
        line_tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        line_tbl.setSelectionMode(QAbstractItemView.NoSelection)
        line_tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        line_tbl.setMinimumHeight(ui_px(150))
        _default_thr = _safe_float(snr_value)
        if not np.isfinite(_default_thr) or _default_thr <= 0:
            _default_thr = 3.0
        snr_spins = []
        for r, (_i, lbl, cen) in enumerate(snr_lines):
            it = QTableWidgetItem(lbl)
            it.setFlags((it.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable)
            # Unticked: S/N is computed only for a line the user ticks, never on
            # opening the dialog (see snr_line_map for the permanent cache).
            it.setCheckState(Qt.Unchecked)
            line_tbl.setItem(r, 0, it)
            wl_it = QTableWidgetItem(f'{cen:.2f}')
            wl_it.setFlags(Qt.ItemIsEnabled)
            line_tbl.setItem(r, 1, wl_it)
            sp = QDoubleSpinBox()
            sp.setRange(-1e9, 1e9)
            sp.setDecimals(3)
            sp.setSingleStep(0.5)
            sp.setValue(_default_thr)
            line_tbl.setCellWidget(r, 2, sp)
            snr_spins.append(sp)
        slay.addWidget(line_tbl)

        setall_row = QHBoxLayout()
        setall_row.addWidget(QLabel('Set all thresholds to:'))
        setall_spin = QDoubleSpinBox()
        setall_spin.setRange(-1e9, 1e9); setall_spin.setDecimals(3)
        setall_spin.setSingleStep(0.5); setall_spin.setValue(_default_thr)
        setall_row.addWidget(setall_spin)
        setall_btn = QPushButton('Apply to all')
        setall_row.addWidget(setall_btn)
        setall_row.addStretch()
        slay.addLayout(setall_row)

        srow = QHBoxLayout()
        srow.addWidget(QLabel('Keep where  S/N'))
        snr_op = QComboBox()
        snr_op.setFixedWidth(ui_px(80))
        for disp, _tok in OPS:
            snr_op.addItem(disp)
        srow.addWidget(snr_op)
        srow.addWidget(QLabel('its own threshold, in'))
        rb_any = QRadioButton('any line')
        rb_all = QRadioButton('all lines')
        rb_any.setChecked(True)          # reproduces the old per-line behaviour
        grp = QButtonGroup(dlg)
        grp.addButton(rb_any); grp.addButton(rb_all)
        srow.addWidget(rb_any); srow.addWidget(rb_all)
        srow.addStretch()
        snr_help_btn = QPushButton('?')
        snr_help_btn.setFixedWidth(ui_px(28))
        snr_help_btn.setToolTip('How S/N is measured, and what all / any mean')
        snr_help_btn.clicked.connect(
            lambda: QMessageBox.information(dlg, 'S/N mask \u2014 Help',
                                            self.SNR_MASK_HELP))
        srow.addWidget(snr_help_btn)
        slay.addLayout(srow)

        snr_preview = QLabel()
        snr_preview.setWordWrap(True)
        slay.addWidget(snr_preview)
        slay.addStretch()

        def _snr_checked():
            """[(label, centroid, threshold)] for every ticked line."""
            out = []
            for row_i, (_i, lbl, cen) in enumerate(snr_lines):
                it = line_tbl.item(row_i, 0)
                if it is not None and it.checkState() == Qt.Checked:
                    out.append((lbl, cen, float(snr_spins[row_i].value())))
            return out

        def _snr_keep_mask():
            """(keep_bool (ny,nx), combined_snr_map, note) or (None, None, why).

            Cached on the set of centroids: S/N touches every spaxel x every
            line, and the user toggles the operator and threshold far more often
            than the line selection.
            """
            if FITS_DATA is None or wavelengths is None:
                return None, None, 'Open a cube first.'
            picked = _snr_checked()
            if not picked:
                return None, None, ('No lines ticked. Tick at least one line, or '
                                    'define lines in the model first.')
            cens = [c for _l, c, _t in picked]
            thrs = [t for _l, _c, t in picked]
            # Per-line maps come from the permanent cache: a line already
            # computed (this session, a previous open of this dialog, or a
            # previous session via the .snr_cache.npz beside the cube) is reused;
            # only a newly ticked line is computed. Thresholds never recompute.
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                maps = self._snr_per_line_maps(cens)
            except Exception as e:
                return None, None, f'S/N could not be computed: {e}'
            finally:
                QApplication.restoreOverrideCursor()
            if not maps:
                return None, None, 'No usable S/N maps for the ticked lines.'
            tok = OPS[snr_op.currentIndex()][1]
            tests = []
            for m, thr in zip(maps, thrs):
                a = np.asarray(m, dtype=float)
                if tok == '>':
                    tests.append(a > thr)
                elif tok == '<':
                    tests.append(a < thr)
                elif tok == 'abs>':
                    tests.append(np.abs(a) > thr)
                else:
                    tests.append(np.abs(a) < thr)
            stack = np.stack(tests, axis=0)
            keep = stack.all(axis=0) if rb_all.isChecked() else stack.any(axis=0)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                combined = np.nanmax(np.stack([np.asarray(m, float) for m in maps],
                                              axis=0), axis=0)
            return keep, combined, None

        def _snr_refresh(*_):
            keep, _comb, why = _snr_keep_mask()
            if keep is None:
                snr_preview.setText(f'<i>{why}</i>')
                return
            live = hcss._live(FITS_DATA)
            nk = int((keep & live).sum())
            nt = int(live.sum())
            mode = 'all' if rb_all.isChecked() else 'any'
            picked = _snr_checked()
            thrs = sorted({t for _l, _c, t in picked})
            thr_txt = (f'{thrs[0]:g}' if len(thrs) == 1
                       else f'{thrs[0]:g}\u2013{thrs[-1]:g}, per line')
            snr_preview.setText(
                f"Keep <b>{nk}</b> of <b>{nt}</b> spaxels "
                f"(S/N {OPS[snr_op.currentIndex()][0]} {thr_txt} in "
                f"<b>{mode}</b> of {len(picked)} ticked line(s)); "
                f"mask out <b>{nt - nk}</b>.")

        def _set_all():
            v = setall_spin.value()
            for sp in snr_spins:
                sp.blockSignals(True); sp.setValue(v); sp.blockSignals(False)
            _snr_refresh()

        setall_btn.clicked.connect(_set_all)
        line_tbl.itemChanged.connect(_snr_refresh)
        snr_op.currentIndexChanged.connect(_snr_refresh)
        for _sp in snr_spins:
            _sp.valueChanged.connect(_snr_refresh)
        rb_any.toggled.connect(_snr_refresh)
        _snr_refresh()

        # ── Button row: ? | Visualize | Accept | Unmask | Cancel ──────────
        btn_row = QHBoxLayout()
        help_btn = QPushButton('?')
        help_btn.setFixedWidth(ui_px(28))
        help_btn.setToolTip('Explain masking, maps and operators')
        help_btn.clicked.connect(
            lambda: QMessageBox.information(dlg, 'Mask — Help', HELP))
        btn_row.addWidget(help_btn)
        btn_row.addStretch()

        visualize_btn = QPushButton('Visualize')
        accept_btn    = QPushButton('Accept mask')
        unmask_btn    = QPushButton('Unmask')
        cancel_btn    = QPushButton('Cancel')
        visualize_btn.setToolTip('Preview the kept region as a contour (does not apply)')
        accept_btn.setToolTip('Apply the mask to the displayed maps')
        unmask_btn.setToolTip('Remove any active mask')
        for b in (visualize_btn, accept_btn, unmask_btn, cancel_btn):
            btn_row.addWidget(b)
        outer.addLayout(btn_row)

        def _snr_fields():
            """(keep_field, mask_array, combined_map) for the S/N tab, or Nones."""
            keep, combined, why = _snr_keep_mask()
            if keep is None:
                QMessageBox.information(self, 'Mask Spaxels', why)
                return None, None, None
            live = hcss._live(FITS_DATA)
            keep_field = np.where(live, keep.astype(float), np.nan)
            return keep_field, (live & ~keep), combined

        def _active_fields():
            """Whichever tab is in front decides what Visualize/Accept act on."""
            if tabs.currentWidget() is snr_tab:
                return _snr_fields()
            cur = _current(announce=True)
            if cur is None:
                return None, None, None
            m, op = cur
            kf, ma = self._mask_keep_field(m, op, spin.value())
            return kf, ma, None

        def _on_visualize():
            keep_field, _ma, _c = _active_fields()
            if keep_field is None:
                return
            # Same visual language as the self-sky panel: red hatch over what is
            # masked OUT, cyan outline on the boundary. An outline alone leaves
            # "which side is kept?" ambiguous on a disconnected mask.
            vw.show_sky_region_preview(keep_field)

        def _on_accept():
            global snr_map, snr_value
            _kf, mask_array, combined = _active_fields()
            if mask_array is None:
                return
            if combined is not None:
                # Keep the legacy S/N globals in step so templates, the batch
                # manifest's snr_threshold and the N-sigma contour keep working
                # now that this tab owns the S/N gate. The template form is
                # "any line, >", so a stricter criterion (all / a different
                # operator) records a permissive 0 there and leaves the display
                # mask — which also gates the fit — to carry the real rule.
                snr_map = combined
                # A template carries ONE threshold applied as "any line, >", so
                # the export is exact only when every ticked line shares the
                # same cut. Otherwise record a permissive 0 and let the display
                # mask (which also gates the fit) carry the real per-line rule.
                _thrs = {t for _l, _c, t in _snr_checked()}
                portable = (rb_any.isChecked() and
                            OPS[snr_op.currentIndex()][1] == '>' and
                            len(_thrs) == 1)
                snr_value = float(next(iter(_thrs))) if portable else 0.0
                invalidate_snr_cache('S/N mask applied')
                try:
                    vw.set_snr_contour_visible(True)
                except Exception:
                    pass
            vw.clear_mask_preview()
            vw._spaxel_mask = mask_array
            vw._spaxel_mask_saved = mask_array   # what the HUD Mask button toggles
            vw._sync_mask_hud()
            vw.redraw_current_image()
            dlg.accept()

        def _on_unmask():
            global snr_value
            vw.clear_mask_preview()
            vw._spaxel_mask = None
            vw._spaxel_mask_saved = None
            vw._sync_mask_hud()
            # Drop the S/N gate too. Leaving snr_value set would keep the fit
            # silently gated by a threshold with nothing on screen to show it.
            snr_value = 0.0
            try:
                vw.set_snr_contour_visible(False)
            except Exception:
                pass
            vw.redraw_current_image()
            dlg.accept()

        def _on_cancel():
            # Leave any already-applied mask intact; just drop the preview.
            vw.clear_mask_preview()
            dlg.reject()

        visualize_btn.clicked.connect(_on_visualize)
        accept_btn.clicked.connect(_on_accept)
        unmask_btn.clicked.connect(_on_unmask)
        cancel_btn.clicked.connect(_on_cancel)
        dlg.rejected.connect(vw.clear_mask_preview)  # safety: X / Esc

        # show(), not exec_(): a modal dialog would block the very interaction
        # this feature is for. The reference must be held or Python garbage-
        # collects the dialog the moment this method returns.
        self._mask_dlg = dlg
        vw.tool_host.adopt('mask', dlg, 'Mask Spaxels')

    def _params_from_fit_row(self, base_params, rows):
        """Seed a copy of base_params from a neighbour spaxel's fitted values.

        rows: the df_fit rows for one spaxel (one per line). Sets each line's
        amp/cen/sigma initial guess (and region-1 continuum) to the neighbour's
        best-fit values, clamped to bounds. Derived (expr-constrained) params
        are skipped — they are non-varying and recomputed from their reference.
        """
        p = base_params.copy()
        try:
            rows = rows.sort_values('LineID')
        except Exception:
            pass
        for idx, (_, r) in enumerate(rows.iterrows(), start=1):
            for key, col in ((f'amp{idx}', 'amp_fit'),
                             (f'cen{idx}', 'cen_fit'),
                             (f'sigma{idx}', 'sigma_fit')):
                if key in p and p[key].vary:
                    v = _safe_float(r.get(col))
                    if np.isfinite(v):
                        lo, hi = p[key].min, p[key].max
                        if lo is not None and np.isfinite(lo):
                            v = max(v, lo)
                        if hi is not None and np.isfinite(hi):
                            v = min(v, hi)
                        p[key].value = v
        # Region-1 linear continuum, if the neighbour recorded it and it varies.
        first = rows.iloc[0] if len(rows) else None
        if first is not None:
            for key, col in (('slope1', 'cont_region1_slope_fit'),
                             ('intercept1', 'cont_region1_intercept_fit')):
                if key in p and p[key].vary:
                    v = _safe_float(first.get(col))
                    if np.isfinite(v):
                        p[key].value = v
        return p

    # ── Targeted multi-start (Phase C: fallback for Rectify survivors) ───────
    def _component_pairs(self):
        """Model-order (1-based) index pairs of two-component lines that share a
        rest wavelength, e.g. (narrow, broad). Ordered narrow-first by σ guess.
        """
        if 'Rest Wavelength' not in df.columns:
            return []
        groups = {}
        for idx, (_, r) in enumerate(df.iterrows(), start=1):
            rw = _safe_float(r.get('Rest Wavelength'))
            sig = _safe_float(r.get('Sigma_0'))
            if np.isfinite(rw):
                groups.setdefault(round(rw, 4), []).append((idx, sig))
        pairs = []
        for members in groups.values():
            if len(members) == 2:
                members.sort(key=lambda t: (t[1] if np.isfinite(t[1]) else np.inf))
                pairs.append((members[0][0], members[1][0]))  # (narrow, broad)
        return pairs

    @staticmethod
    def _seed_param(p, key, value):
        """Set a free param's value, clamped to its bounds. Skips derived
        (expr-constrained / non-varying) params so constraints stay intact."""
        if key not in p or not p[key].vary or value is None or not np.isfinite(value):
            return
        lo, hi = p[key].min, p[key].max
        if lo is not None and np.isfinite(lo):
            value = max(value, lo)
        if hi is not None and np.isfinite(hi):
            value = min(value, hi)
        p[key].value = value

    def _targeted_restarts(self, base_params):
        """Physically-motivated restart parameter sets for the known 2-component
        failure modes (narrow-only, broad-only, swapped, equal-split). Best-effort:
        only free params are edited; returns [(label, Parameters), ...]."""
        pairs = self._component_pairs()
        if not pairs:
            return []

        def _amp_floor(p, key):
            lo = p[key].min if key in p else None
            return lo if (lo is not None and np.isfinite(lo)) else 0.0

        variants = []
        # narrow-only / broad-only: drive the other component's amplitude to ~0.
        for label, kill_broad in (('narrow-only', True), ('broad-only', False)):
            p = base_params.copy()
            for (i_n, i_b) in pairs:
                tgt = f'amp{i_b}' if kill_broad else f'amp{i_n}'
                self._seed_param(p, tgt, _amp_floor(p, tgt))
            variants.append((label, p))
        # swapped: exchange amp & σ between the two components.
        p = base_params.copy()
        for (i_n, i_b) in pairs:
            for stem in ('amp', 'sigma'):
                a, b = f'{stem}{i_n}', f'{stem}{i_b}'
                if a in p and b in p:
                    va, vb = p[a].value, p[b].value
                    self._seed_param(p, a, vb)
                    self._seed_param(p, b, va)
        variants.append(('swapped', p))
        # equal-split: average amp & σ across the pair.
        p = base_params.copy()
        for (i_n, i_b) in pairs:
            for stem in ('amp', 'sigma'):
                a, b = f'{stem}{i_n}', f'{stem}{i_b}'
                if a in p and b in p:
                    avg = 0.5 * (p[a].value + p[b].value)
                    self._seed_param(p, a, avg)
                    self._seed_param(p, b, avg)
        variants.append(('equal-split', p))
        return variants

    @staticmethod
    def _good_donors(i, j, good_set, scores, radius_cap=3, k=3):
        """The best good spaxels near (i, j) to seed a repair from.

        Searches Chebyshev rings outward — radius 1 is the 8 immediate
        neighbours, radius 2 the next 16, and so on — and returns the members of
        the FIRST ring that contains any good spaxel, ranked best-score-first and
        truncated to `k`. Nearer donors are always preferred over better-scoring
        distant ones: the spatial-coherence assumption weakens with distance, so
        a merely-adequate neighbour is a more honest prior than an excellent
        spaxel three pixels away.

        Growing the radius is what lets the interior of a large bad patch get a
        real spatial seed at all; at radius 1 only its rim has good neighbours.

        Returns (donors, radius) with donors a list of (x, y), or ([], 0).
        """
        for r in range(1, max(1, int(radius_cap)) + 1):
            ring = []
            for di in range(-r, r + 1):
                for dj in range(-r, r + 1):
                    # Ring, not filled square: inner radii were already searched.
                    if max(abs(di), abs(dj)) != r:
                        continue
                    nb = (i + di, j + dj)
                    if nb in good_set:
                        ring.append(nb)

            if ring:
                ring.sort(key=lambda xy: scores.get(xy, np.inf))
                return ring[:max(1, int(k))], r
        return [], 0

    def _fit_candidate(self, z, candidate_params, criteria=None):
        """Fit the current spaxel with candidate_params and return
        (score, good, rows) WITHOUT committing: the rows fit_spaxel appended are
        popped back off fit_results so the caller can keep only the best
        candidate. A failed/degenerate candidate returns (+inf, False, rows).

        `criteria` is a HyperCube_Quality criteria list; the score is the
        composite badness over the enabled metrics (lower is better) and `good`
        is the AND-gate over them. With criteria=None the module defaults apply,
        which is the core/continuum ratio at 2.0 — the historical behaviour.
        """
        global fit_results
        if criteria is None:
            criteria = hcq.default_criteria()
        snap = len(fit_results)
        self.fit_spaxel(z, max_nfev=512, params_to_use=candidate_params)
        rows = fit_results[snap:]
        del fit_results[snap:]
        if not rows:
            return np.inf, False, rows
        # Quality columns are per spaxel, repeated across the line rows.
        return hcq.score(rows[0], criteria), hcq.is_good(rows[0], criteria), rows

    def _staged_fit(self, model, y, params, wavelengths, max_nfev):
        """Sequential core→outflow fit (breaks the narrow/broad degeneracy).

        Stage 1 fits the narrow core(s) with the broad amplitudes suppressed;
        Stage 2 freezes the core + continuum and fits each broad component to
        the residual (where it is the only feature and cannot collapse onto the
        core); Stage 3 is a joint polish from that solution. Falls back to a
        single joint fit if there are no narrow/broad pairs or on any error.
        Operates in the already-flux-rescaled parameter space.
        """
        try:
            pairs = self._component_pairs()
        except Exception:
            pairs = []
        if not pairs:
            return model.fit(y, params, x=wavelengths, max_nfev=max_nfev)

        try:
            broad_amps = {f'amp{i_b}' for (_i_n, i_b) in pairs}
            cont_prefixes = ('slope', 'intercept', 'polyc', 'knoty')  # slope→slope_int too
            orig_vary = {name: p.vary for name, p in params.items()}

            # Stage 1 — core only: suppress free broad amplitudes.
            p1 = params.copy()
            for k in broad_amps:
                if k in p1 and not p1[k].expr:
                    p1[k].set(value=0.0, vary=False)
            r1 = model.fit(y, p1, x=wavelengths, max_nfev=max_nfev)

            # Stage 2 — broad on the residual: freeze core + continuum, free broad.
            p2 = r1.params.copy()
            for name, p in p2.items():
                if name in broad_amps:
                    if not p.expr:
                        p.set(value=params[name].value, vary=True)  # reset to broad init
                        if params[name].min is not None:
                            p.min = params[name].min
                        if params[name].max is not None:
                            p.max = params[name].max
                elif name.startswith('offset_vel') or name.startswith('ratio'):
                    continue  # broad's constraint helpers stay free
                elif (name.startswith(('amp', 'cen', 'sigma')) or
                      name.startswith(cont_prefixes)):
                    if p.expr is None:
                        p.vary = False  # freeze narrow core + continuum
            r2 = model.fit(y, p2, x=wavelengths, max_nfev=max_nfev)

            # Stage 3 — joint polish from the staged solution.
            p3 = r2.params.copy()
            for name, p in p3.items():
                if p.expr is None and name in orig_vary:
                    p.vary = orig_vary[name]
            return model.fit(y, p3, x=wavelengths, max_nfev=max(64, max_nfev // 2))
        except Exception as e:
            print(f"Staged fit fell back to joint fit: {type(e).__name__}: {e}")
            return model.fit(y, params, x=wavelengths, max_nfev=max_nfev)



    def save_fit_result_fitsfile(self):
        """Save df_fit results as a multi-extension FITS file with WCS-based RA/Dec mapping."""
        wcs = self.viewer_window.wcs
        print('Saving cube fit to FITS file')
    
        # Prompt user for file save location
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(self, "Save File", "", "FITS Files (*.fits);;All Files (*)", options=options)
        
        if not file_path:
            print("File save canceled.")
            return
    
        # Replace "nan" and "NaN" strings with actual NaNs
        df_fit.replace(["nan", "NaN"], np.nan, inplace=True)
    
        # Convert coordinate columns to int
        df_fit[["spaxel_x", "spaxel_y"]] = df_fit[["spaxel_x", "spaxel_y"]].astype(int)
    
        #   Convert spaxel coordinates to RA, Dec using the 3D WCS
        spaxel_x = df_fit["spaxel_x"].values
        spaxel_y = df_fit["spaxel_y"].values
        spaxel_z = np.zeros_like(spaxel_x)  # Placeholder for spectral axis
        
        ra_vals, dec_vals, _ = wcs.all_pix2world(spaxel_x, spaxel_y, spaxel_z, 0)

        
        # Identify unique spectral lines
        unique_lines = np.unique(df_fit['LineName'])
        extensions = []
    
        # Create a Primary HDU
        primary_hdu = fits.PrimaryHDU()
        extensions.append(primary_hdu)
    
        # Generate image maps for each line and each fit parameter.
        # Every map is paired with its 1σ uncertainty map, and σ is written as a
        # velocity dispersion (km/s) — the same unit the GUI and the CSV use.
        _flux_bunit = flux_unit_str()
        map_specs = [
            # (HDU stem, value column, error column, converter, BUNIT)
            ('amp',   'amp_fit',   'amp_std',   None,             _flux_bunit),
            ('cen',   'cen_fit',   'cen_std',   None,             wave_unit_name()),
            ('vel',   'vel_fit',   'vel_std',   None,             'km/s'),
            ('sigma', 'sigma_fit', 'sigma_std', 'kms',            'km/s'),
        ]
        ny_map, nx_map = int(FITS_DATA.shape[-2]), int(FITS_DATA.shape[-1])

        for line in unique_lines:
            line_df = df_fit[df_fit['LineName'] == line]
            for stem, val_col, err_col, conv, bunit in map_specs:
                for col, suffix, comment in ((val_col, '', 'best-fit value'),
                                             (err_col, '_std', '1-sigma uncertainty')):
                    if col not in line_df.columns:
                        continue
                    image_map = np.full((ny_map, nx_map), np.nan)
                    for _, row in line_df.iterrows():
                        x, y = int(row["spaxel_x"]), int(row["spaxel_y"])
                        # σ (and its error) live in Å internally → km/s on output,
                        # both scaled by the *fitted* centroid of the same spaxel.
                        image_map[y, x] = (sigma_wl_to_kms(row[col], row['cen_fit'])
                                           if conv == 'kms' else _safe_float(row[col]))
                    hdu = fits.ImageHDU(data=image_map, name=f"{stem}{suffix}_{line}")
                    hdu.header.update(wcs.to_header())  # Add WCS info
                    hdu.header['BUNIT'] = (bunit, f'{stem} {comment}')
                    extensions.append(hdu)

        # Stellar kinematics maps (one HDU per quantity), if a stellar cube fit
        # has been run.
        if isinstance(df_stellar, pd.DataFrame) and len(df_stellar) > 0 \
                and 'spaxel_x' in df_stellar.columns:
            ny, nx = int(FITS_DATA.shape[-2]), int(FITS_DATA.shape[-1])
            # One map per (quantity, stellar region). With >1 region the HDU name
            # is suffixed with the region id; a single region keeps the bare names.
            if 'region_ID' in df_stellar.columns:
                _srids = sorted(int(r) for r in df_stellar['region_ID'].dropna().unique())
            else:
                _srids = [None]
            _multi = len(_srids) > 1
            for srid in _srids:
                _rows = (df_stellar if srid is None
                         else df_stellar[df_stellar['region_ID'] == srid])
                for scol, sname in [('stellar_V', 'stellar_vel'),
                                    ('stellar_sigma', 'stellar_sigma'),
                                    ('stellar_h3', 'stellar_h3'),
                                    ('stellar_h4', 'stellar_h4'),
                                    ('stellar_chi2', 'stellar_chi2')]:
                    if scol not in df_stellar.columns:
                        continue
                    smap = np.full((ny, nx), np.nan)
                    for _, row in _rows.iterrows():
                        smap[int(row['spaxel_y']), int(row['spaxel_x'])] = _safe_float(row.get(scol))
                    hduname = f'{sname}_r{srid}' if (_multi and srid is not None) else sname
                    shdu = fits.ImageHDU(data=smap, name=hduname)
                    try:
                        shdu.header.update(wcs.to_header())
                    except Exception:
                        pass
                    # pPXF reports V and σ in km/s; h3/h4/χ² are dimensionless.
                    shdu.header['BUNIT'] = ('km/s' if scol in ('stellar_V', 'stellar_sigma')
                                            else '', f'{sname}')
                    extensions.append(shdu)

        # Write all extensions to FITS file
        hdulist = fits.HDUList(extensions)
        hdulist.writeto(file_path, overwrite=True)
    
        print(f"FITS file saved to {file_path}")
        

    def open_measurement_errors_dialog(self):
        """Choose where per-pixel 1σ flux uncertainties come from.

        Either an error/variance/inverse-variance cube (an extension of the
        science file or a sidecar file), or the empirical estimate measured from
        the line-free continuum inside each fit window. Whatever is chosen here
        weights the fit and is recorded per spaxel in the fit output.
        """
        vw = self.viewer_window
        if FITS_DATA is None:
            QMessageBox.information(self, 'Measurement Errors',
                                    'Open a cube first.')
            return

        dlg = QDialog(self)
        dlg.setWindowTitle('Measurement Errors')
        lay = QVBoxLayout(dlg)

        blurb = QLabel(
            'Per-pixel 1σ flux uncertainties. The fit is weighted by 1/σ inside '
            'each fit window,\nso this choice sets every reported parameter '
            'uncertainty (amp_std, cen_std, vel_std, σ_std).')
        blurb.setStyleSheet('color: gray;')
        lay.addWidget(blurb)

        current = QLabel(f"Currently: {ERROR_INFO.get('source', HyperCube_Noise.SRC_EMPIRICAL)}")
        current.setStyleSheet('font-weight: bold;')
        lay.addWidget(current)

        group = QButtonGroup(dlg)
        rb_cube = QRadioButton('Error cube')
        rb_emp = QRadioButton(
            'Empirical — robust noise from the line-free continuum inside each '
            'fit window (DER_SNR)')
        group.addButton(rb_cube); group.addButton(rb_emp)
        lay.addWidget(rb_cube)

        # File + extension + flavour, indented under the "Error cube" radio.
        form = QGridLayout()
        form.setContentsMargins(24, 0, 0, 8)
        path_edit = QLineEdit(str(ERROR_INFO.get('path')
                                  or getattr(vw, 'fits_path', '') or ''))
        browse = QPushButton('Browse…')
        ext_combo = QComboBox()
        kind_combo = QComboBox()
        for kind in (HyperCube_Noise.KIND_VAR, HyperCube_Noise.KIND_SIGMA,
                     HyperCube_Noise.KIND_IVAR):
            kind_combo.addItem(HyperCube_Noise.KIND_LABELS[kind], kind)
        form.addWidget(QLabel('File:'), 0, 0)
        form.addWidget(path_edit, 0, 1)
        form.addWidget(browse, 0, 2)
        form.addWidget(QLabel('Extension:'), 1, 0)
        form.addWidget(ext_combo, 1, 1, 1, 2)
        form.addWidget(QLabel('Values are:'), 2, 0)
        form.addWidget(kind_combo, 2, 1, 1, 2)
        lay.addLayout(form)
        lay.addWidget(rb_emp)

        note = QLabel(
            'Spaxels already fitted keep the uncertainties they were fitted with; '
            're-fit to apply a change.')
        note.setStyleSheet(f'color: gray; {ui_font_css("small")}')
        lay.addWidget(note)

        def repopulate():
            """List the candidate extensions of the file in the path box."""
            ext_combo.clear()
            cands = HyperCube_Noise.candidate_extensions(
                path_edit.text().strip(), FITS_DATA.shape, getattr(vw, 'fits_ext', 0))
            for c in cands:
                if c['is_sci']:
                    continue
                tag = '' if c['match'] else '  — shape mismatch'
                kind = f"  [{HyperCube_Noise.KIND_LABELS[c['kind']]}]" if c['kind'] else ''
                ext_combo.addItem(f"{c['ext']}: {c['name']}  {tuple(c['shape'])}{kind}{tag}",
                                  (c['ext'], c['kind'], c['match']))
            if ext_combo.count() == 0:
                ext_combo.addItem('(no image extensions found)', None)
            # Prefer the current selection, else the first shape-matching guess.
            want_ext = ERROR_INFO.get('ext')
            for i in range(ext_combo.count()):
                data = ext_combo.itemData(i)
                if data and want_ext is not None and data[0] == want_ext:
                    ext_combo.setCurrentIndex(i)
                    return
            for i in range(ext_combo.count()):
                data = ext_combo.itemData(i)
                if data and data[2] and data[1]:
                    ext_combo.setCurrentIndex(i)
                    return

        def sync_kind():
            data = ext_combo.currentData()
            if data and data[1]:
                idx = kind_combo.findData(data[1])
                if idx >= 0:
                    kind_combo.setCurrentIndex(idx)

        def pick_file():
            fn, _ = QFileDialog.getOpenFileName(
                dlg, 'Select an error / variance cube', os.path.dirname(path_edit.text() or ''),
                'FITS Files (*.fits *.fits.gz *.fit);;All Files (*)')
            if fn:
                path_edit.setText(fn)
                repopulate()
                sync_kind()

        browse.clicked.connect(pick_file)
        ext_combo.currentIndexChanged.connect(sync_kind)
        path_edit.editingFinished.connect(repopulate)

        def sync_enabled():
            for w in (path_edit, browse, ext_combo, kind_combo):
                w.setEnabled(rb_cube.isChecked())
        rb_cube.toggled.connect(sync_enabled)

        repopulate()
        if ERROR_CUBE is not None:
            rb_cube.setChecked(True)
            idx = kind_combo.findData(ERROR_INFO.get('kind'))
            if idx >= 0:
                kind_combo.setCurrentIndex(idx)
        else:
            rb_emp.setChecked(True)
            sync_kind()
        sync_enabled()

        btns = QHBoxLayout()
        btns.addStretch()
        cancel_btn = QPushButton('Cancel')
        apply_btn = QPushButton('Apply')
        apply_btn.setDefault(True)
        btns.addWidget(cancel_btn); btns.addWidget(apply_btn)
        lay.addLayout(btns)
        cancel_btn.clicked.connect(dlg.reject)

        def apply_choice():
            if rb_emp.isChecked():
                set_error_cube(None, {'mode': 'empirical',
                                      'source': HyperCube_Noise.SRC_EMPIRICAL})
                print('Measurement errors: empirical (line-free continuum, DER_SNR)')
                dlg.accept()
                return
            data = ext_combo.currentData()
            if not data:
                QMessageBox.warning(dlg, 'Measurement Errors',
                                    'No usable extension is selected.')
                return
            spec = {'mode': 'ext' if path_edit.text().strip() == str(getattr(vw, 'fits_path', ''))
                    else 'file',
                    'path': path_edit.text().strip(), 'ext': int(data[0]),
                    'kind': kind_combo.currentData(),
                    'label': os.path.basename(path_edit.text().strip())}
            try:
                info = vw.apply_error_cube_spec(spec, announce=True)
            except Exception as e:
                QMessageBox.critical(dlg, 'Measurement Errors', str(e))
                return
            QMessageBox.information(
                dlg, 'Measurement Errors',
                f"Using {info['source']}\n"
                f"{100 * info.get('good_fraction', 0):.1f}% of pixels have a usable σ.")
            dlg.accept()

        apply_btn.clicked.connect(apply_choice)
        dlg.exec_()

    # ── Rest-frame model templates ───────────────────────────────────────
    #
    # A template is the model with the galaxy taken out of it: rest wavelengths,
    # velocity offsets from systemic, intrinsic dispersions. Saving converts the
    # current model out of the observed frame; loading converts a template into
    # it for whatever cube is open. See HyperCube_Templates_SPEC.md.

    def _template_lsf(self):
        """The LSF for the open cube, or None (with a dialog) if unknown."""
        try:
            return hct.lsf_for_cube(FITS_HEADER, wavelengths)
        except Exception as e:
            QMessageBox.warning(
                self, 'Templates',
                f'No line-spread function is known for this cube:\n\n{e}\n\n'
                'Templates store intrinsic velocity dispersions, which cannot be '
                'converted without one. Add the instrument to HyperCube_LSF.py.')
            return None

    def save_template(self):
        """Write the current model out as a rest-frame template."""
        if FITS_DATA is None or not len(df):
            QMessageBox.warning(self, 'Save Template',
                                'Load a cube and build a model first.')
            return
        z = _safe_float(df_obs.loc[0, 'redshift']) if len(df_obs) else np.nan
        if not np.isfinite(z):
            QMessageBox.warning(
                self, 'Save Template',
                'This cube has no redshift set. A template is stored in the rest '
                'frame, so the redshift is what makes the conversion possible — '
                'set it with the "z:" button first.')
            return
        lsf = self._template_lsf()
        if lsf is None:
            return

        path, _ = QFileDialog.getSaveFileName(
            self, 'Save Template', '',
            'HyperCube Template (*.hct.csv);;All Files (*)')
        if not path:
            return
        if not path.endswith('.hct.csv'):
            path = path[:-4] if path.endswith('.csv') else path
            path += '.hct.csv'
        try:
            t = hct.template_from_model(
                df_obs, df_cont, df, lsf,
                meta={'instrument': str(FITS_HEADER.get('INSTRUME', '')).strip(),
                      'template_name': os.path.splitext(
                          os.path.basename(path))[0].replace('.hct', ''),
                      'snr_threshold': snr_value,
                      'sequential': bool(getattr(self, '_sequential_fit', False)),
                      'n_components': int(pd.to_numeric(
                          df['Rest Wavelength'], errors='coerce').round(4)
                          .value_counts().max())})
            hct.write_template(path, t)
        except Exception as e:
            QMessageBox.critical(self, 'Save Template', f'Could not save:\n{e}')
            return

        notes = getattr(t, 'conversion_notes', [])
        msg = (f'Saved {len(t.lines)} lines and {len(t.regions)} continuum '
               f'region(s) to\n{os.path.basename(path)}\n\n'
               f'LSF: {lsf.label}')
        if notes:
            # Not a warning — a statement about what the numbers now mean.
            msg += (f'\n\n{len(notes)} sigma bound(s) were below the instrumental '
                    'width, so as intrinsic values they are "no constraint" and '
                    'were stored as 0. Applying this template will show them at '
                    "the instrument's own floor, which varies with wavelength.")
        QMessageBox.information(self, 'Save Template', msg)
        print(f'Template saved: {path}')

    def load_template(self):
        """Apply a rest-frame template to the cube that is currently open."""
        global df, df_cont, df_obs, snr_map, snr_value
        global base_df_cont, base_df, spaxel_overrides
        if FITS_DATA is None:
            QMessageBox.warning(self, 'Load Template', 'Open a cube first.')
            return
        z = _safe_float(df_obs.loc[0, 'redshift']) if len(df_obs) else np.nan
        if not np.isfinite(z):
            QMessageBox.warning(
                self, 'Load Template',
                'This cube has no redshift set. A template is stored in the rest '
                'frame, so the redshift is what places its lines — set it with '
                'the "z:" button first.')
            return
        lsf = self._template_lsf()
        if lsf is None:
            return

        path, _ = QFileDialog.getOpenFileName(
            self, 'Load Template', '',
            'HyperCube Template (*.hct.csv *.csv);;All Files (*)')
        if not path:
            return

        # Applying a template reads a reference spectrum and recomputes the S/N
        # map over the whole cube — on a MUSE cube that is long enough to look
        # like a hang, so it borrows the status-bar bar the FITS loader uses.
        vw = self.viewer_window
        vw._load_progress_begin(path, what='template')
        try:
            self._load_template_impl(path, z, lsf)
        finally:
            vw._load_progress_end()

    def _load_template_impl(self, path, z, lsf):
        """The work of `load_template`; the wrapper owns the progress bar."""
        global df, df_cont, df_obs, snr_map, snr_value
        global base_df_cont, base_df, spaxel_overrides
        vw = self.viewer_window
        vw._load_progress(5, 'Reading template…')
        try:
            t = hct.read_template(path)
        except Exception as e:
            QMessageBox.critical(self, 'Load Template', str(e))
            return

        try:
            regions_obs = [(_safe_float(r['x1_rest_A']) * (1 + z),
                            _safe_float(r['x2_rest_A']) * (1 + z))
                           for _, r in t.regions.iterrows()]
            ref = getattr(self.viewer_window, 'current_spaxel', None)
            # The reference spaxel's own spectrum seeds this galaxy's continuum
            # and sets the amplitude scale above it. Without it the model would
            # start with a zero continuum, far below the data.
            vw._load_progress(20, 'Measuring the continuum from this cube…')
            ref_spec, ref_xy = hct.reference_spectrum(
                FITS_DATA, wavelengths, regions_obs,
                ref_xy=(int(ref[0]), int(ref[1])) if ref else None)
            vw._load_progress(45, 'Placing lines at this redshift…')
            new_obs, new_cont, new_df, rep = hct.expand(
                t, z, wavelengths, lsf,
                target_name=(str(df_obs.loc[0, 'sourcename']) if len(df_obs) else ''),
                ref_spectrum=ref_spec,
                instrument=FITS_HEADER.get('INSTRUME'))
        except Exception as e:
            QMessageBox.critical(self, 'Load Template',
                                 f'Could not apply this template:\n\n{e}')
            return
        if not len(new_df):
            QMessageBox.warning(
                self, 'Load Template',
                'None of this template\'s lines fall inside this cube\'s '
                'wavelength coverage.')
            return

        # Keep this cube's own source name / redshift / R; the template has no
        # business overwriting them, and R came from the cube itself.
        new_obs.loc[0, 'sourcename'] = df_obs.loc[0, 'sourcename']
        new_obs.loc[0, 'redshift'] = df_obs.loc[0, 'redshift']
        if str(df_obs.loc[0, 'resolvingpower']).strip():
            new_obs.loc[0, 'resolvingpower'] = df_obs.loc[0, 'resolvingpower']
        df_obs, df_cont, df = new_obs, new_cont, new_df

        # A template defines a new model, so the locked per-spaxel schema and any
        # overrides taken against the old one no longer describe anything.
        base_df_cont = base_df = None
        spaxel_overrides = {}

        vw._load_progress(60, 'Applying constraints…')
        thresh = _safe_float(t.meta.get('snr_threshold'))
        applied_snr = ''
        if np.isfinite(thresh) and thresh > 0:
            try:
                vw._load_progress(65, 'Computing the S/N map…')
                d_lam = float(np.median(np.diff(wavelengths)))
                snr_map = compute_snr_map(FITS_DATA, wavelengths, df['Centroid_0'],
                                          50 * d_lam, 60 * d_lam, 70 * d_lam)
                snr_value = float(thresh)
                invalidate_snr_cache('template applied')
                n_pass = int(np.nansum(snr_map >= snr_value))
                # Show it: a mask you cannot see is a mask you will forget is
                # there, and the template just changed which spaxels it selects.
                self.viewer_window.set_snr_contour_visible(True)
                applied_snr = (f'\n\nS/N mask from the template: >= {snr_value:g} '
                               f'({n_pass} spaxels pass), shown as a red contour.')
            except Exception as e:
                applied_snr = f'\n\nS/N mask could not be applied: {e}'

        vw._load_progress(90, 'Rebuilding the fit panel…')
        self.rebuild_fit_panel(show_fit=False)
        vw._load_progress(100)

        lines = [f'Applied {t.name!r} to {os.path.basename(getattr(self.viewer_window, "fits_path", "") or "this cube")}.',
                 f'{len(df)} of {len(t.lines)} lines, '
                 f'{len(df_cont)} of {len(t.regions)} continuum region(s).',
                 f'LSF: {rep.lsf_label}',
                 f'Continuum seeded from spaxel {ref_xy}; amplitude scale '
                 f'{rep.amp_scale:.4g}']
        if rep.dropped_lines:
            lines.append('\nOutside this cube\'s coverage, so dropped:')
            lines += [f'   {nm} ({why})' for nm, why, _ in rep.dropped_lines[:8]]
        if rep.dropped_constraints:
            lines.append(f'\n{len(rep.dropped_constraints)} constraint(s) naming a '
                         'dropped line were removed.')
        for grp, action, detail in rep.kgroup_actions:
            lines.append(f'\nK-group {grp}: {action} — {detail}')
        QMessageBox.information(self, 'Load Template',
                                '\n'.join(lines) + applied_snr)
        print('\n'.join(lines))

    def save_cube_fit(self):
        global df, df_cont, df_obs, df_fit, df_stellar
        """Save csv storing galaxy, observation, and cube fit data"""
        print('Saving cube fit to csv file')
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(self, "Save File", "", "CSV Files (*.csv);;All Files (*)", options=options)
        
        if file_path:
            self.write_cube_fit_csv(file_path)
            print(f"CSV File saved: {file_path}")

    def write_cube_fit_csv(self, file_path):
        """Write the five-section fit CSV (Save Cube Fit (CSV) and any local hand-off use it)."""
        global df, df_cont, df_obs, df_fit, df_stellar
        with open(file_path, 'w', newline='') as file:
            writer = csv.writer(file)

            # Write df_obs (Observation information)
            writer.writerow(df_obs.columns)  # Header for df_obs
            writer.writerows(df_obs.values)  # Data for df_obs

            # Insert an empty row to separate the sections
            writer.writerow([])
            
            # Self-sky provenance rides in the units block so a corrected
            # cube's fit can never be mistaken for an uncorrected one.
            _ss = selfsky_provenance()
            writer.writerow(['wavelength scale factor', 'flux scale factor',
                             'flux unit', 'wavelength unit', 'velocity unit']
                            + list(_ss.keys()))

            writer.writerow([self.viewer_window.WLscalefactor,
                             self.viewer_window.fluxscalefactor,
                             flux_unit_str(), wave_unit_name(), 'km/s']
                            + list(_ss.values()))

            # Insert an empty row to separate the sections
            writer.writerow([])
            
            # Write df_cont (continuum information)
            _cont_out = to_export_units(df_cont)
            writer.writerow(_cont_out.columns)  # Header for df_cont
            writer.writerows(_cont_out.values)  # Data for df_cont

            # Insert an empty row for separation
            writer.writerow([])

            # Write df (line information); σ in km/s, units in the names
            _df_out = to_export_units(df)
            writer.writerow(_df_out.columns)  # Header for df
            writer.writerows(_df_out.values)  # Data for df

            # Insert an empty row for separation
            writer.writerow([])

            # Write df_fit (Fitting results); σ in km/s, units in the names
            _fit_out = to_export_units(df_fit)
            writer.writerow(_fit_out.columns)  # Header for df_fit
            writer.writerows(_fit_out.values)  # Data for df_fit

            # Write df_stellar (per-spaxel stellar kinematics), if any. This
            # extra section is optional; older loaders simply ignore it.
            if isinstance(df_stellar, pd.DataFrame) and len(df_stellar) > 0:
                _stel_out = to_export_units(df_stellar)
                writer.writerow([])
                writer.writerow(_stel_out.columns)
                writer.writerows(_stel_out.values)

            
            
        
    def _update_fit_actions(self):
        """Enable the menu actions that need a cube fit whenever df_fit changes."""
        has_fit = isinstance(globals().get('df_fit'), pd.DataFrame) and len(df_fit) > 0
        for act in getattr(getattr(self, 'viewer_window', None), '_fit_actions', ()):
            act.setEnabled(has_fit)

    def load_cube_fit(self):
        global df, df_cont, df_fit, df_obs, viewing_fit, df_stellar
        """Open a CSV file and load it into the dataframes"""
        print('opening file')
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Open File", "", "CSV Files (*.csv);;All Files (*)", options=options)
    
        if file_path:
            with open(file_path, 'r', newline='') as file:
                reader = csv.reader(file)
                rows = [row for row in reader]  # Don't remove empty rows yet
    
            # Find all the empty rows that separate the dataframes
            split_indices = [i for i, row in enumerate(rows) if not any(row)]
            
            if len(split_indices) < 3:
                raise ValueError("CSV file doesn't have enough sections separated by blank rows")
            
            # Read df_obs (first section)
            df_obs = pd.DataFrame(rows[:split_indices[0]][1:], columns=rows[0])  # Exclude header row from data
            df_obs = df_obs.apply(pd.to_numeric, errors='ignore')  # Convert numeric columns if possible
    
            self.source_name_button.setText('Source: '+str(df_obs['sourcename'].item()))
            self.source_redshift_button.setText('z: '+str(df_obs['redshift'].item()))
            self.resolving_power_button.setText('R: '+str(df_obs['resolvingpower'].item()))
            
            df_scale_header_index = split_indices[0] + 1
            while df_scale_header_index < len(rows) and not any(rows[df_scale_header_index]):
                df_scale_header_index += 1
            
            df_scale_data_start = df_scale_header_index + 1
            df_scale_data_end = split_indices[1]
            
            df_scale = pd.DataFrame(rows[df_scale_data_start:df_scale_data_end], 
                                  columns=rows[df_scale_header_index])
            df_scale = df_scale.apply(pd.to_numeric, errors='ignore')
            
            
            
            # Read df_cont (second section, after first empty row)
            df_cont_header_index = split_indices[1] + 1
            while df_cont_header_index < len(rows) and not any(rows[df_cont_header_index]):
                df_cont_header_index += 1
                
            df_cont_data_start = df_cont_header_index + 1
            df_cont_data_end = split_indices[2]
            
            df_cont = pd.DataFrame(rows[df_cont_data_start:df_cont_data_end],
                                  columns=rows[df_cont_header_index])
            df_cont = df_cont.apply(pd.to_numeric, errors='ignore')
            df_cont = from_export_units(df_cont)

            # Normalise the spline columns. Older CSVs predate them → default to
            # linear with empty knots; for spline rows parse the "[...]" strings
            # back into float lists.
            if 'cont_type' not in df_cont.columns:
                df_cont['cont_type'] = 'linear'
            df_cont['cont_type'] = df_cont['cont_type'].fillna('linear').replace(
                {'': 'linear', 'nan': 'linear'})
            for _kcol in ('knots_x', 'knots_y_0', 'knots_y_fit',
                          'poly_coef_0', 'poly_coef_fit'):
                if _kcol not in df_cont.columns:
                    df_cont[_kcol] = [[] for _ in range(len(df_cont))]
                else:
                    df_cont[_kcol] = df_cont[_kcol].apply(_as_float_list)
            if 'poly_degree' not in df_cont.columns:
                df_cont['poly_degree'] = np.nan

            # Read df (third section, after second empty row)
            df_header_index = split_indices[2] + 1
            while df_header_index < len(rows) and not any(rows[df_header_index]):
                df_header_index += 1
                
            df_data_start = df_header_index + 1
            df_data_end = split_indices[3]
            
            df = pd.DataFrame(rows[df_data_start:df_data_end],
                             columns=rows[df_header_index])
            df = df.apply(pd.to_numeric, errors='ignore')
            # Back to internal units/names (σ → Å); accepts older CSVs too.
            df = from_export_units(df)
            
            # Read df_fit (fourth section, after third empty row)
            df_fit_header_index = split_indices[3] + 1
            while df_fit_header_index < len(rows) and not any(rows[df_fit_header_index]):
                df_fit_header_index += 1
                
            df_fit_data_start = df_fit_header_index + 1
            # Bound df_fit by the next blank row if an extra (df_stellar) section
            # follows; otherwise read to the end (old format).
            df_fit_data_end = split_indices[4] if len(split_indices) >= 5 else len(rows)

            df_fit = pd.DataFrame(rows[df_fit_data_start:df_fit_data_end],
                                 columns=rows[df_fit_header_index])
            df_fit = df_fit.apply(pd.to_numeric, errors='ignore')
            # Back to internal units/names (σ → Å); accepts older CSVs too.
            df_fit = from_export_units(df_fit)
            check_csv_wave_unit([df, df_fit], 'this fit CSV')

            # Optional df_stellar section (per-spaxel stellar kinematics → maps).
            df_stellar = pd.DataFrame({})
            if len(split_indices) >= 5:
                _sh = split_indices[4] + 1
                while _sh < len(rows) and not any(rows[_sh]):
                    _sh += 1
                if _sh < len(rows):
                    df_stellar = pd.DataFrame(rows[_sh + 1:], columns=rows[_sh])
                    df_stellar = df_stellar.apply(pd.to_numeric, errors='ignore')
                    df_stellar = from_export_units(df_stellar)
            
            if 'RA' not in df_fit.columns:
                df_fit['RA'] = self.viewer_window.pixel_to_ra_dec(df_fit['spaxel_x'],df_fit['spaxel_y'])[0]
                df_fit['Dec'] = self.viewer_window.pixel_to_ra_dec(df_fit['spaxel_x'],df_fit['spaxel_y'])[1]
            
            # Spline/poly continuum columns hold lists / type strings, not
            # scalars — keep them out of the numeric coercion below (which
            # strips '[]'). poly_degree stays numeric (handled normally).
            _spline_cols = [c for c in df_fit.columns
                            if ('knots' in c) or ('poly_coef' in c) or c.endswith('_cont_type')]

            # Define column groups for conversion
            float_columns = [
                col for col in df_fit.columns
                if col not in (["color", "success", "LineName", "LineID",
                                "spaxel_x", "spaxel_y", "region_ID"] + _spline_cols)
            ]

            int_columns = ["LineID", "spaxel_x", "spaxel_y", "region_ID"]

            # Replace "nan" and "NaN" strings with actual NaNs (skip the spline
            # list/type columns so their "[...]" / 'spline' values survive).
            _nonspline = [c for c in df_fit.columns if c not in _spline_cols]
            df_fit[_nonspline] = df_fit[_nonspline].replace(["nan", "NaN"], np.nan)

            # Convert columns to float; strip numpy-array brackets (e.g. '[1.23]')
            # that can appear when a column was saved with array-valued cells.
            def _to_float(s):
                return pd.to_numeric(
                    s.astype(str).str.strip().str.strip('[]'), errors='coerce'
                )
            df_fit[float_columns] = df_fit[float_columns].apply(_to_float)
            # Parse the spline knot / poly coefficient columns back into lists.
            for _kc in _spline_cols:
                if ('knots' in _kc) or ('poly_coef' in _kc):
                    df_fit[_kc] = df_fit[_kc].apply(_as_float_list)
            
            # Convert integer columns (use Int64 dtype to allow NaNs)
            df_fit[int_columns] = df_fit[int_columns].astype("Int64")
            
            # Remove any current actors from the spectrum plot
            # for frame_id in np.unique(df_cont['region_ID']):
            #     df_cont.loc[(df_cont["region_ID"] == frame_id)]['lineactor'].item().remove()
            # self.viewer_window.spectrum_canvas.draw()
            
            # Rebuild the fit-params frames + spectrum overlays from the
            # dataframes just loaded.
            self.rebuild_fit_panel(show_fit=True)
            print(f"File loaded: {file_path}")

    def rebuild_fit_panel(self, show_fit=True, x=None, y=None):
        """Rebuild the fit-params frames (and spectrum fit overlays) from the
        current global df_cont / df / df_fit. Shared by Load Fit and Load
        Session so both repopulate the panel identically.

        x, y optionally select which spaxel's fit to draw in the spectrum
        (defaults to the first fitted spaxel for backward compatibility).
        """
        global df, df_cont, df_fit, df_obs, viewing_fit
        self._update_fit_actions()
        self.buttons_dict.clear()
        # Clear existing frames
        for i in reversed(range(self.scroll_layout.count())):  # reverse to avoid index shift
            widget = self.scroll_layout.itemAt(i).widget()
            if isinstance(widget, QFrame):
                self.scroll_layout.removeWidget(widget)
                widget.deleteLater()

        # Rebuild the toolbar + region cards
        self.add_spaxel_info_frame('Observation Data', df_cont, df, df_obs)
        have_fit = (show_fit and isinstance(df_fit, pd.DataFrame) and len(df_fit) > 0)
        # Which spaxel's fit to overlay on the spectrum
        if have_fit:
            _fx = x if x is not None else df_fit.iloc[0]['spaxel_x']
            _fy = y if y is not None else df_fit.iloc[0]['spaxel_y']
        if len(df_cont) > 0:
            for ID in np.unique(df_cont['region_ID']):
                ID = np.int64(ID)
                self.add_spectral_frame('Spectral Region '+str(ID+1), df_cont, df, ID, addframe=False)
                if have_fit:
                    self.viewer_window.rebuild_plot(
                        region_ID=ID, from_file=True, show_init=False, show_fit=True,
                        x=_fx, y=_fy)
        if have_fit:
            self.fitloaded = True
            viewing_fit = True



    def line(self, x, m, b):
        return m*x+b
    
    # Define a Gaussian function
    def gaussian_function(self, x, amp, mu, sigma):
        return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)

    def generalized_model(self, x, m, b, *gaussian_params):
        """
        Model combining a linear continuum and multiple Gaussian components.
    
        Parameters:
        - x: ndarray, input x values
        - m: float, slope of the linear continuum
        - b: float, intercept of the linear continuum
        - *gaussian_params: list, flattened parameters for each Gaussian in the form (A1, mu1, sigma1, A2, mu2, sigma2, ...)
    
        Returns:
        - y: ndarray, model values
        """
        # Linear component
        y = self.line(x, m, b)
        
        # Add each Gaussian
        num_gaussians = len(gaussian_params) // 3
        for i in range(num_gaussians):
            A = gaussian_params[3 * i]
            mu = gaussian_params[3 * i + 1]
            sigma = gaussian_params[3 * i + 2]
            y += self.gaussian_function(x, A, mu, sigma)
        
        return y
    


    def _stellar_baseline_total(self, spaxel):
        """Sum of all stellar regions' baselines over `wavelengths` for `spaxel`
        (zero outside each stellar region's range, and zero if no stellar region)."""
        total = np.zeros(np.asarray(wavelengths, float).shape)
        if not isinstance(df_cont, pd.DataFrame) or 'cont_type' not in df_cont.columns:
            return total
        xy = (int(spaxel[0]), int(spaxel[1])) if spaxel is not None else None
        lam = np.asarray(wavelengths, float)
        for rid in df_cont.loc[df_cont['cont_type'] == 'stellar', 'region_ID']:
            region = df_cont.loc[np.int64(df_cont['region_ID']) == np.int64(rid)]
            x1 = float(region['x1'].item()); x2 = float(region['x2'].item())
            y = np.nan_to_num(self.viewer_window._region_baseline(
                region, lam, use_fit=False, xy=xy))
            mask = (lam >= x1) & (lam <= x2)
            total[mask] += y[mask]
        return total

    def _fit_quality_metrics(self, spectrum, wavelengths, result, flux_scale):
        """Calibrated, scale-free goodness-of-fit statistics for one spaxel.

        The native rchisq is an unweighted, flux-rescaled sum-of-squares with no
        noise model, so it is ~constant offset from a true reduced chi-square and
        not comparable across spaxels of different brightness. These metrics fix
        that without touching the fit:

        - qa_chisq_cont : reduced chi-square over off-line (continuum) pixels,
          normalised by a robust per-spaxel noise estimate. ~1 for a good fit.
        - qa_core_cont_ratio : mean(resid^2) in the line cores / mean(resid^2)
          in the continuum. Noise-independent (scale-free); ~1 good, >>1 = the
          line profile is poorly fit (e.g. a missed peak).
        - qa_signed_resid_z : signed summed residual in the cores / (noise*sqrt N);
          large positive = model under-predicts (missed flux), negative = over.
        - qa_runs_z : standardised Wald-Wolfowitz runs statistic on the sign of
          the core residuals; large |z| = systematic shape error.
        """
        nan = float('nan')
        out = {'qa_noise': nan, 'qa_chisq_cont': nan, 'qa_chisq_core': nan,
               'qa_core_cont_ratio': nan, 'qa_signed_resid_z': nan, 'qa_runs_z': nan}
        try:
            model = np.asarray(result.best_fit, dtype=float) * flux_scale
            lam = np.asarray(wavelengths, dtype=float)
            data = np.asarray(spectrum, dtype=float)
            if model.shape != data.shape or model.shape != lam.shape:
                return out
            resid = data - model
            finite = np.isfinite(resid) & np.isfinite(lam)

            # In-fit mask = union of the continuum regions' wavelength spans.
            in_fit = np.zeros_like(lam, dtype=bool)
            nreg = len(df_cont)
            for r in range(1, nreg + 1):
                ks, ke = f'x{r}_start', f'x{r}_end'
                if ks in result.params and ke in result.params:
                    x0 = float(result.params[ks].value)
                    x1 = float(result.params[ke].value)
                    in_fit |= (lam >= min(x0, x1)) & (lam <= max(x0, x1))
            if not in_fit.any():
                in_fit = finite.copy()
            in_fit &= finite

            # Core mask = (a) ±2.5σ around the fitted centroid UNION
            # (b) the full allowed centroid range ±2.5·σ_pad.
            # Including (b) catches missed peaks that sit inside the
            # parameter bounds but outside the fitted window — without
            # it a fit that completely misses the line scores as "good".
            core = np.zeros_like(lam, dtype=bool)
            nlines = len(np.unique(df['Line_ID'])) if 'Line_ID' in df.columns else 0
            for i in range(1, nlines + 1):
                ck, sk = f'cen{i}', f'sigma{i}'
                if ck in result.params and sk in result.params:
                    cen = float(result.params[ck].value)
                    sig = abs(float(result.params[sk].value))
                    if np.isfinite(cen) and np.isfinite(sig) and sig > 0:
                        core |= np.abs(lam - cen) <= 2.5 * sig
                        # Expand to allowed centroid window (part b).
                        p_cen = result.params[ck]
                        cen_lo = (float(p_cen.min)
                                  if p_cen.min is not None and np.isfinite(float(p_cen.min))
                                  else cen)
                        cen_hi = (float(p_cen.max)
                                  if p_cen.max is not None and np.isfinite(float(p_cen.max))
                                  else cen)
                        p_sig = result.params[sk]
                        sig_lo = (float(p_sig.min)
                                  if p_sig.min is not None and np.isfinite(float(p_sig.min))
                                  else sig)
                        sig_pad = max(sig, sig_lo) * 2.5
                        core |= (lam >= cen_lo - sig_pad) & (lam <= cen_hi + sig_pad)
            core &= in_fit
            cont = in_fit & ~core

            r_core, r_cont = resid[core], resid[cont]
            n_core, n_cont = r_core.size, r_cont.size
            if n_cont >= 5:
                noise = 1.4826 * np.median(np.abs(r_cont - np.median(r_cont)))
                out['qa_noise'] = float(noise)
                if noise > 0:
                    out['qa_chisq_cont'] = float(np.mean(r_cont**2) / noise**2)
                    if n_core >= 1:
                        out['qa_chisq_core'] = float(np.mean(r_core**2) / noise**2)
                        out['qa_signed_resid_z'] = float(
                            np.sum(r_core) / (noise * np.sqrt(n_core)))
                mc = np.mean(r_cont**2)
                if n_core >= 1 and mc > 0:
                    out['qa_core_cont_ratio'] = float(np.mean(r_core**2) / mc)

            # Wald-Wolfowitz runs test on the sign of the core residuals.
            if n_core >= 10:
                signs = np.sign(r_core)
                signs = signs[signs != 0]
                npos = int((signs > 0).sum()); nneg = int((signs < 0).sum())
                ntot = npos + nneg
                if npos > 0 and nneg > 0 and ntot > 1:
                    runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
                    mu = 2.0 * npos * nneg / ntot + 1.0
                    var = (2.0 * npos * nneg * (2.0 * npos * nneg - ntot)
                           / (ntot**2 * (ntot - 1)))
                    if var > 0:
                        out['qa_runs_z'] = float((runs - mu) / np.sqrt(var))
        except Exception as e:
            print(f"QA-metrics warning: {type(e).__name__}: {e}")
        return out

    def fit_spaxel(self, z, max_nfev=256, params_to_use=None, prior=None):
        """Serial single-spaxel fit. Thin wrapper around the shared, Qt-free
        kernel HyperCube_fit.fit_one_spaxel so the serial and parallel ("Fit
        Cube") paths produce identical results. Appends result rows to the
        global fit_results (used by single-spaxel fits and Rectify)."""
        global fit_results
        vw = self.viewer_window
        # A 1D spectrum has no spaxel grid; treat it as the single spaxel (0, 0).
        if vw.current_spaxel is None and vw.is_1d_spectrum:
            vw.current_spaxel = (0, 0)
        cx, cy = int(vw.current_spaxel[0]), int(vw.current_spaxel[1])
        if vw.is_1d_spectrum is False:
            spectrum = vw.get_spectrum_at_spaxel(cx, cy)
        else:
            spectrum = FITS_DATA

        # Stellar baseline for this spaxel (zeros if no stellar region). This
        # also lazily recomputes/repopulates STELLAR_CACHE for the spaxel.
        stellar_baseline = self._stellar_baseline_total((cx, cy))
        try:
            _ra, _dec = vw.pixel_to_ra_dec(cx, cy)
        except Exception:
            _ra, _dec = np.nan, np.nan

        # Per-region stellar kinematics for the result rows (from the cache the
        # baseline step just ensured).
        stellar_kin = {}
        if isinstance(df_cont, pd.DataFrame) and 'cont_type' in df_cont.columns:
            for rid in df_cont.loc[df_cont['cont_type'] == 'stellar', 'region_ID']:
                rid = int(np.int64(rid))
                sc = STELLAR_CACHE.get((cx, cy, rid))
                if sc is not None:
                    stellar_kin[rid] = sc

        rows = HyperCube_fit.fit_one_spaxel(
            spectrum, stellar_baseline, wavelengths, params_to_use,
            piecewise_model, df, df_cont, z, max_nfev,
            getattr(self, '_sequential_fit', False), (cx, cy), _ra, _dec,
            stellar_kin, sigma_at_spaxel(cx, cy), noise_source_label(), prior=prior)
        fit_results.extend(rows)



    def _snr_map_cache_key(self, linewl, search_window_width, continuum_offset, continuum_width):
        """Everything the S/N map depends on — deliberately NOT the threshold.

        Includes `_SNR_FORMULA_VERSION`, so a map cached (or restored from a
        session) under an older definition of S/N is recomputed rather than
        silently reused.

        The map is a property of the cube, the wavelength grid, the line centres
        and the three window widths; `Nsigma` only picks the contour level drawn
        on top of it. Keyed on the cube's identity rather than its contents: a
        (14792, 146, 129) cube is far too large to hash, and every path that
        replaces or rescales the array calls `invalidate_snr_cache()`.
        """
        vw = self.viewer_window
        try:
            centroids = tuple(np.round(df['Centroid_0'].astype(float).to_numpy(), 6))
        except (KeyError, TypeError, ValueError):
            centroids = ()
        wl = wavelengths
        wl_sig = ((len(wl), round(float(wl[0]), 8), round(float(wl[-1]), 8))
                  if wl is not None and len(wl) else ())
        # `linewl` does not currently enter the computation (the loop reads
        # Centroid_0 straight off df), but it is keyed anyway so that if it ever
        # starts to, a stale map cannot survive the change.
        return (
            _SNR_FORMULA_VERSION,
            str(getattr(vw, 'fits_path', '')), int(getattr(vw, 'fits_ext', 0)),
            tuple(np.shape(FITS_DATA)), wl_sig, centroids,
            tuple(_as_float_list(linewl)),
            search_window_width, continuum_offset, continuum_width,
        )

    def compute_snr_map(self, search_window_width, continuum_offset, continuum_width):
        """The S/N map for the current model. The definition itself lives in the
        module-level `compute_snr_map`, which the headless runner shares so the
        two cannot drift apart the way the parameter builders did."""
        return compute_snr_map(FITS_DATA, wavelengths, df['Centroid_0'],
                               search_window_width, continuum_offset,
                               continuum_width)

    def calculate_snr_map(self, linewl, Nsigma, search_window_width=None, continuum_offset=None, continuum_width=None):
        """
        Calculate an SNR map using wavelength units (same as 'wavelengths' array),
        and draw the `Nsigma` contour over the cube image.

        The map is cached: `Nsigma` does not enter the computation at all, so
        changing only the threshold reuses the stored map and just redraws the
        contour.

        Parameters:
            linewl (float or array-like): Central wavelength(s) of the emission line(s)
            Nsigma (float): SNR threshold for contour drawing
            search_window_width (float): Width of search window around line center (in wavelength units)
            continuum_offset (float): Offset from line center to start continuum regions (in wavelength units)
            continuum_width (float): Width of continuum regions (in wavelength units)

        Returns:
            snr_map (numpy.ndarray): 2D array of max SNR values across emission lines for each spaxel
        """
        global snr_map, snr_value, _SNR_CACHE

        # Set default window sizes if not specified
        if search_window_width is None:
            search_window_width = 50 * np.median(np.diff(wavelengths))  # 10x wavelength step

        if continuum_offset is None:
            continuum_offset = 60 * np.median(np.diff(wavelengths))  # 20x wavelength step

        if continuum_width is None:
            continuum_width = 70 * np.median(np.diff(wavelengths))  # 30x wavelength step

        key = self._snr_map_cache_key(linewl, search_window_width,
                                      continuum_offset, continuum_width)
        cached = _SNR_CACHE.get('map') if _SNR_CACHE.get('key') == key else None
        if cached is not None:
            snr_map = cached
            print(f'Re-using the cached S/N map; masking at {Nsigma}-sigma.')
        else:
            print(f'Calculating S/N map for line_wl = {linewl}, masking at {Nsigma}-sigma!')
            t0 = time.perf_counter()
            snr_map = self.compute_snr_map(search_window_width, continuum_offset,
                                           continuum_width)
            _SNR_CACHE = {'key': key, 'map': snr_map}
            print(f'  S/N map computed in {time.perf_counter() - t0:.2f} s '
                  f'(cached — changing the threshold alone will reuse it).')

        # Draw through the viewer's own contour path so the artists are tracked
        # and survive the next redraw, and switch the toggle on so the user can
        # see (and undo) that the mask is being shown.
        snr_value = float(Nsigma)
        self.viewer_window.set_snr_contour_visible(True)
        self.viewer_window.canvas.draw()
        self.viewer_window.spectrum_canvas.draw_idle()

        return snr_map




    def clear_spaxel_fit(self):
        try:
            self._clear_spaxel_fit_impl()
        except Exception as e:
            import traceback
            traceback.print_exc()
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.critical(None, 'Error', f'Could not clear spaxel fit:\n\n{type(e).__name__}: {e}')

    def _edit_mode(self):
        """True when the panel is editing a single spaxel's per-spaxel model."""
        vw = getattr(self, 'viewer_window', None)
        return vw is not None and getattr(vw, '_edit_spaxel', None) is not None

    def _ask_edit_seed(self, have_fit):
        """Ask how to seed the editable values when entering edit mode.
        Returns 'fit', 'base', or None (cancelled)."""
        from PyQt5.QtWidgets import QMessageBox
        box = QMessageBox(self)
        box.setWindowTitle('Edit Spaxel Model')
        box.setText('Seed the editable initial guesses from:')
        fit_btn  = box.addButton("This spaxel's fit", QMessageBox.AcceptRole)
        base_btn = box.addButton('Base template',     QMessageBox.AcceptRole)
        cancel_btn = box.addButton(QMessageBox.Cancel)
        if not have_fit:
            fit_btn.setEnabled(False)
        box.exec_()
        clicked = box.clickedButton()
        if clicked is cancel_btn:
            return None
        return 'fit' if clicked is fit_btn else 'base'

    def _seed_override_from_fit(self, ov_cont, ov_df, fit_rows):
        """Copy this spaxel's fitted values into the override's initial-guess
        columns (line amp/cen/sigma and per-region continuum params)."""
        # Lines
        for _, fr in fit_rows.iterrows():
            lid = _safe_float(fr.get('LineID'))
            if not np.isfinite(lid):
                continue
            mask = ov_df['Line_ID'].astype(float) == lid
            if np.isfinite(_safe_float(fr.get('amp_fit'))):
                ov_df.loc[mask, 'Amp_0'] = float(fr['amp_fit'])
            if np.isfinite(_safe_float(fr.get('cen_fit'))):
                ov_df.loc[mask, 'Centroid_0'] = float(fr['cen_fit'])
            if np.isfinite(_safe_float(fr.get('sigma_fit'))):
                ov_df.loc[mask, 'Sigma_0'] = float(fr['sigma_fit'])
        # Continuum (region index N is 1-based, matching fit_spaxel's cont_region{N}_)
        for p in range(len(ov_cont)):
            idx = ov_cont.index[p]
            rid = ov_cont.iloc[p]['region_ID']
            N = p + 1
            if 'region_ID' in fit_rows.columns:
                rrows = fit_rows[fit_rows['region_ID'].astype(float) == _safe_float(rid)]
            else:
                rrows = fit_rows
            if len(rrows) == 0:
                continue
            rr = rrows.iloc[0]
            pfx = f'cont_region{N}_'
            ctype = str(rr.get(pfx + 'cont_type', 'linear'))
            if ctype == 'spline':
                ov_cont.at[idx, 'cont_type'] = 'spline'
                if (pfx + 'knots_x') in rr:
                    ov_cont.at[idx, 'knots_x'] = _as_float_list(rr[pfx + 'knots_x'])
                if (pfx + 'knots_y_fit') in rr:
                    ov_cont.at[idx, 'knots_y_0'] = _as_float_list(rr[pfx + 'knots_y_fit'])
            elif ctype == 'poly':
                ov_cont.at[idx, 'cont_type'] = 'poly'
                if (pfx + 'poly_coef_fit') in rr:
                    ov_cont.at[idx, 'poly_coef_0'] = _as_float_list(rr[pfx + 'poly_coef_fit'])
                if (pfx + 'poly_degree') in rr:
                    ov_cont.at[idx, 'poly_degree'] = _safe_float(rr[pfx + 'poly_degree'])
            else:
                ov_cont.at[idx, 'cont_type'] = 'linear'
                if (pfx + 'slope_fit') in rr:
                    ov_cont.at[idx, 'Slope_0'] = _safe_float(rr[pfx + 'slope_fit'])
                if (pfx + 'intercept_fit') in rr:
                    ov_cont.at[idx, 'Intercept_0'] = _safe_float(rr[pfx + 'intercept_fit'])

    def _clear_spaxel_fit_impl(self):
        global df_fit, df_cont, df, viewing_fit, base_df_cont, base_df, spaxel_overrides

        vw = self.viewer_window
        if vw.current_spaxel is None:
            return
        cx, cy = int(vw.current_spaxel[0]), int(vw.current_spaxel[1])

        # Capture the base template lazily (e.g. a fit/session predating this).
        if base_df_cont is None:
            base_df_cont = df_cont.copy(deep=True)
            base_df = df.copy(deep=True)
            if 'lineactor' in base_df_cont.columns:
                base_df_cont['lineactor'] = None
            if 'curveactor' in base_df.columns:
                base_df['curveactor'] = None

        # Snapshot this spaxel's fit rows before dropping them (for 'seed from fit').
        fit_rows = None
        if isinstance(df_fit, pd.DataFrame) and len(df_fit) > 0 and 'spaxel_x' in df_fit.columns:
            fit_rows = df_fit[(df_fit['spaxel_x'] == cx) & (df_fit['spaxel_y'] == cy)].copy()

        seed = self._ask_edit_seed(have_fit=(fit_rows is not None and len(fit_rows) > 0))
        if seed is None:
            return  # cancelled

        # Stash originals so "Cancel Edit" can restore the pre-Clear state.
        vw._edit_orig_fit_rows = fit_rows.copy() if fit_rows is not None else None
        vw._edit_prev_override = spaxel_overrides.get((cx, cy))

        # Build the override: a base copy whose values may be re-seeded from the fit.
        ov_cont = base_df_cont.copy(deep=True)
        ov_df   = base_df.copy(deep=True)
        if 'lineactor' in ov_cont.columns:
            ov_cont['lineactor'] = None
        if 'curveactor' in ov_df.columns:
            ov_df['curveactor'] = None
        if seed == 'fit' and fit_rows is not None and len(fit_rows) > 0:
            self._seed_override_from_fit(ov_cont, ov_df, fit_rows)

        spaxel_overrides[(cx, cy)] = {'df_cont': ov_cont, 'df': ov_df}

        # Drop this spaxel's rows from df_fit
        if isinstance(df_fit, pd.DataFrame) and len(df_fit) > 0 and 'spaxel_x' in df_fit.columns:
            df_fit = df_fit[~((df_fit['spaxel_x'] == cx) & (df_fit['spaxel_y'] == cy))].reset_index(drop=True)

        # Activate the override and enter edit mode (lock so hover can't change spaxel).
        df_cont = ov_cont
        df = ov_df
        vw._edit_spaxel = (cx, cy)
        vw.locked = True
        if hasattr(vw, 'red_rect'):
            vw.red_rect.set_edgecolor('#cc2222')
            vw.canvas.draw_idle()

        # Grey out the existing (bad) fit curves in place — don't remove them
        for _line in vw.spectrum_ax.lines[:]:
            if _line.get_label() != '_child0':
                _line.set_color('#888888')
                _line.set_alpha(0.45)
        vw.spectrum_canvas.draw_idle()

        # Blue box marks the spaxel under edit
        vw._init_guess_spaxel = (cx, cy)
        if vw._blue_rect is not None:
            vw._place_spaxel_box(vw._blue_rect, cx, cy)
            vw._blue_rect.set_visible(True)
            vw.canvas.draw_idle()

        if isinstance(df_fit, pd.DataFrame) and len(df_fit) == 0:
            viewing_fit = False

        # Rebuild the panel from the override (edit mode disables +Line/+Region/delete).
        self.rebuild_fit_panel(show_fit=False, x=cx, y=cy)
        # Draw the editable init-guess model OVER the greyed reference so the
        # continuum 'lineactor' exists (needed by graphical 'g' editing) and the
        # user sees the model they're about to adjust.
        for rid in np.unique(np.int64(df_cont['region_ID'])):
            vw.rebuild_plot(rid, from_file=True, show_init=True, show_fit=False, x=cx, y=cy)
        vw.spectrum_canvas.draw_idle()
        # This spaxel's fit was just removed from df_fit; a map still showing its
        # old value would be lying about a spaxel that no longer has a fit.
        self.refresh_displayed_map()
        print(f"Edit mode: spaxel ({cx},{cy}). Adjust guesses, then 'Fit This Spaxel'.")

    def cancel_spaxel_edit(self):
        try:
            self._cancel_spaxel_edit_impl()
        except Exception as e:
            import traceback
            traceback.print_exc()
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.critical(None, 'Error', f'Could not cancel edit:\n\n{type(e).__name__}: {e}')

    def _cancel_spaxel_edit_impl(self):
        """Revert: discard the in-progress edit and restore this spaxel's
        pre-Clear fit and override."""
        global df_fit, df_cont, df, spaxel_overrides, viewing_fit
        vw = self.viewer_window
        if vw._edit_spaxel is None:
            return
        cx, cy = vw._edit_spaxel

        # Restore the override entry to its pre-Clear state.
        if vw._edit_prev_override is not None:
            spaxel_overrides[(cx, cy)] = vw._edit_prev_override
        else:
            spaxel_overrides.pop((cx, cy), None)

        # Restore the original fit rows into df_fit.
        if isinstance(df_fit, pd.DataFrame) and len(df_fit) > 0 and 'spaxel_x' in df_fit.columns:
            df_fit = df_fit[~((df_fit['spaxel_x'] == cx) & (df_fit['spaxel_y'] == cy))].reset_index(drop=True)
        if vw._edit_orig_fit_rows is not None and len(vw._edit_orig_fit_rows) > 0:
            if isinstance(df_fit, pd.DataFrame) and len(df_fit) > 0:
                df_fit = pd.concat([df_fit, vw._edit_orig_fit_rows], ignore_index=True)
            else:
                df_fit = vw._edit_orig_fit_rows.copy()
        if isinstance(df_fit, pd.DataFrame) and len(df_fit) > 0:
            viewing_fit = True

        # Exit edit mode.
        vw._edit_spaxel = None
        vw._edit_orig_fit_rows = None
        vw._edit_prev_override = None
        vw._init_guess_spaxel = None
        if getattr(vw, '_blue_rect', None) is not None:
            vw._blue_rect.set_visible(False)
            vw.canvas.draw_idle()

        # Clear edit-mode curves, then reload the spaxel's model + restored fit.
        for ln in vw.spectrum_ax.lines[:]:
            if ln.get_label() != '_child0':
                try: ln.remove()
                except ValueError: pass
        vw.gaussian_component_lines.clear()
        vw._load_spaxel_model(cx, cy)
        if getattr(vw, '_edited_overlay_on', False):
            vw._draw_edited_overlay()
        if getattr(vw, '_prior_overlay_on', False):
            vw._draw_prior_overlay()
        print(f"Reverted edit for spaxel ({cx},{cy}).")

    def clear_all_fits(self):
        try:
            self._clear_all_fits_impl()
        except Exception as e:
            import traceback
            traceback.print_exc()
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.critical(None, 'Error', f'Could not clear fits:\n\n{type(e).__name__}: {e}')

    def _clear_all_fits_impl(self):
        """Remove ALL fit results for the cube (df_fit, per-spaxel overrides),
        keeping the model definition so the user can re-fit."""
        global df_fit, fit_results, spaxel_overrides, viewing_fit, base_df_cont, base_df
        from PyQt5.QtWidgets import QMessageBox

        has_fits = isinstance(df_fit, pd.DataFrame) and len(df_fit) > 0
        if not has_fits and not spaxel_overrides:
            QMessageBox.information(self, 'Clear All Fits', 'There are no fits to clear.')
            return
        resp = QMessageBox.question(
            self, 'Clear All Fits',
            'Remove ALL fit results for the entire cube (and per-spaxel edits)?\n'
            'The model definition is kept so you can re-fit.',
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
        if resp != QMessageBox.Yes:
            return

        df_fit = pd.DataFrame({})
        fit_results = []
        spaxel_overrides = {}
        viewing_fit = False
        # Stand down the per-spaxel base/override machinery: with no fits to
        # navigate, df_cont/df become the single source of truth again, so model
        # edits (e.g. deleting a region) persist instead of being reloaded from
        # base on lock/unlock/move. Fit Cube recaptures the base template.
        base_df_cont = None
        base_df = None

        vw = self.viewer_window
        # Exit edit mode if active
        vw._edit_spaxel = None
        vw._edit_orig_fit_rows = None
        vw._edit_prev_override = None

        # Remove fit/model curves from the spectrum (keep the raw step-line)
        for ln in vw.spectrum_ax.lines[:]:
            if ln.get_label() != '_child0':
                try: ln.remove()
                except ValueError: pass
        vw.gaussian_component_lines.clear()
        if 'lineactor' in df_cont.columns:
            df_cont['lineactor'] = None
        vw.spectrum_canvas.draw_idle()

        # Hide the edited-spaxel overlay and the init-guess marker
        vw._edited_overlay_on = False
        vw._draw_edited_overlay()
        vw._init_guess_spaxel = None
        if getattr(vw, '_blue_rect', None) is not None:
            vw._blue_rect.set_visible(False)
            vw.canvas.draw_idle()

        # Rebuild the panel with no fit overlay
        self.rebuild_fit_panel(show_fit=False)
        print('Cleared all fits for the cube.')

    # ── Stellar (pPXF) continuum ─────────────────────────────────────────────

    def open_smart_constraints_dialog(self):
        """Open Smart Constraints: auto-assign K-groups, doublet flux ratios,
        and parameter bounds for every line in the model, from a chosen
        physical scenario. See HyperCube_SmartConstraints.build_plan."""
        try:
            self._open_smart_constraints_impl()
        except Exception as e:
            import traceback
            traceback.print_exc()
            QMessageBox.critical(None, 'Smart Constraints', f'{type(e).__name__}: {e}')

    def _smart_constraints_model_sig(self):
        """Fingerprint of everything a Smart Constraints plan is computed
        from: the line table and the redshift. A plan previewed against one
        model must not be applied to another."""
        try:
            z = df_obs.loc[0, 'redshift'] if len(df_obs) else None
        except Exception:
            z = None
        try:
            body = df.to_json(default_handler=str)
        except Exception:
            body = repr(df.values.tolist())
        return (len(df), hash(body), str(z))

    def _open_smart_constraints_impl(self):
        global df
        vw = self.viewer_window
        # A Workbench tab (HyperCube_Workbench_SPEC.md Stage 3): one instance,
        # brought forward if already open; Apply leaves it open.
        if vw.tool_host.bring_front('smart_constraints'):
            return
        if len(df) == 0:
            QMessageBox.information(self, 'Smart Constraints',
                                     'No lines in the model yet — add lines first.')
            return

        dlg = QDialog(self)
        dlg.setWindowTitle('Smart Constraints')
        dlg.setMinimumWidth(ui_px(500))
        v = QVBoxLayout(dlg)

        # ── Scenario ─────────────────────────────────────────────────────
        v.addWidget(QLabel('<b>Physical scenario:</b>'))
        scenario_group = QtWidgets.QButtonGroup(dlg)
        scenario_buttons = {}
        SCENARIO_LABELS = [
            ('quiescent', 'Quiescent / Star-forming — single kinematic component'),
            ('outflow', 'AGN Outflow — core + blueshifted broad component(s)'),
            ('shock', 'Shock / LINER — broad, wide velocity range'),
            ('custom', 'Custom — set toggles manually, no preset'),
        ]
        for key, label in SCENARIO_LABELS:
            rb = QtWidgets.QRadioButton(label, dlg)
            scenario_group.addButton(rb)
            scenario_buttons[key] = rb
            v.addWidget(rb)
        scenario_buttons['quiescent'].setChecked(True)

        # ── Toggles ──────────────────────────────────────────────────────
        v.addWidget(QLabel('<b>Options:</b>'))
        kgroup_cb = QCheckBox('Assign K-groups (core → K1, secondary → K2–K5)', dlg)
        v.addWidget(kgroup_cb)

        ion_row = QHBoxLayout()
        ion_cb = QCheckBox('Split secondary K-group by ionization potential, threshold (eV):', dlg)
        ion_edit = QLineEdit(str(hcsc.DEFAULT_IP_THRESHOLD_EV), dlg)
        ion_edit.setFixedWidth(ui_px(60))
        ion_row.addWidget(ion_cb); ion_row.addWidget(ion_edit); ion_row.addStretch()
        v.addLayout(ion_row)

        rel_cb = QCheckBox('Add relational sigma/amp bounds for secondary components '
                            '(broader + fainter than core)', dlg)
        v.addWidget(rel_cb)

        bounds_cb = QCheckBox('Set absolute sigma / centroid bounds per scenario', dlg)
        v.addWidget(bounds_cb)

        # ── Velocity offset of the broad components from their core ──────
        vel_row = QHBoxLayout()
        vel_cb = QCheckBox('Limit each component\'s velocity offset '
                           '(per-component amounts in the table below)', dlg)
        vel_row.addWidget(vel_cb); vel_row.addStretch()
        v.addLayout(vel_row)

        # ── Per-component-tier bound table ───────────────────────────────
        # One row per component tier actually present in the model, so a single
        # edit sets every primary / every secondary / every tertiary at once —
        # which is the whole point of doing it here rather than line-by-line in
        # the Fit Parameters panel.
        tier_header = QHBoxLayout()
        tier_header.addWidget(QLabel('<b>Per-component bounds:</b>', dlg))
        tier_header.addStretch()
        reset_btn = QPushButton('Reset to scenario defaults', dlg)
        tier_header.addWidget(reset_btn)
        v.addLayout(tier_header)

        tier_cols = ['Component', 'Velocity ± km/s', 'σ / σ_primary', 'amp / amp_primary']
        tier_table = QtWidgets.QTableWidget(0, len(tier_cols), dlg)
        tier_table.setHorizontalHeaderLabels(tier_cols)
        tier_table.verticalHeader().setVisible(False)
        tier_table.horizontalHeader().setStretchLastSection(True)
        tier_table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        v.addWidget(tier_table)

        tier_note = QLabel(
            'Ranges are written as <tt>lo..hi</tt> (<tt>inf</tt> allowed): '
            '<tt>1..inf</tt> = "at least as broad as its primary", '
            '<tt>0..1</tt> = "no brighter than its primary". The primary row\'s '
            'velocity is measured from <b>systemic</b> (rest × 1+z); every other '
            'row from that line\'s own primary component.', dlg)
        tier_note.setWordWrap(True)
        tier_note.setStyleSheet(f'color: gray; {ui_font_css("small")}')
        v.addWidget(tier_note)

        def _populate_tier_table(scenario_key):
            """Fill the table with this scenario's defaults, one row per tier
            the model uses. Ratio cells are meaningless for the primary (it is
            its own reference), so those two cells are blanked and locked."""
            present = hcsc.tiers_present(df) or [1]
            defaults = hcsc.default_tier_bounds(scenario_key, present)
            tier_table.setRowCount(len(present))
            for r, tier in enumerate(present):
                b = defaults[tier]
                label = QtWidgets.QTableWidgetItem(hcsc.tier_label(tier))
                label.setFlags(Qt.ItemIsEnabled)
                label.setData(Qt.UserRole, int(tier))
                tier_table.setItem(r, 0, label)
                tier_table.setItem(r, 1, QtWidgets.QTableWidgetItem(f"{b['dv_kms']:g}"))
                if tier == 1:
                    for c in (2, 3):
                        cell = QtWidgets.QTableWidgetItem('—')
                        cell.setFlags(Qt.ItemIsEnabled)
                        cell.setTextAlignment(Qt.AlignCenter)
                        tier_table.setItem(r, c, cell)
                else:
                    tier_table.setItem(r, 2, QtWidgets.QTableWidgetItem(
                        hcsc._ratio_text(*b['sigma_ratio'])))
                    tier_table.setItem(r, 3, QtWidgets.QTableWidgetItem(
                        hcsc._ratio_text(*b['amp_ratio'])))
            tier_table.resizeColumnsToContents()
            tier_table.horizontalHeader().setStretchLastSection(True)
            # Keep the table exactly as tall as its rows — it is a few rows at
            # most, and a scrollbar on three rows just hides them.
            h = tier_table.horizontalHeader().height() + 2
            for r in range(tier_table.rowCount()):
                h += tier_table.rowHeight(r)
            tier_table.setFixedHeight(h + ui_px(4))

        def _read_tier_table():
            """The table as build_plan's `tier_bounds`. Unreadable cells fall
            back to the scenario default rather than silently dropping the
            constraint, and are repaired in place so the user sees what applied."""
            scenario_key = next(k for k, rb in scenario_buttons.items() if rb.isChecked())
            out = {}
            for r in range(tier_table.rowCount()):
                label = tier_table.item(r, 0)
                if label is None:
                    continue
                tier = int(label.data(Qt.UserRole))
                default = hcsc.default_tier_bounds(scenario_key, [tier])[tier]
                dv = _safe_float(tier_table.item(r, 1).text()
                                 if tier_table.item(r, 1) else '')
                if not (np.isfinite(dv) and dv > 0):
                    dv = default['dv_kms']
                    tier_table.setItem(r, 1, QtWidgets.QTableWidgetItem(f'{dv:g}'))
                entry = {'dv_kms': dv}
                if tier != 1:
                    for col, key in ((2, 'sigma_ratio'), (3, 'amp_ratio')):
                        cell = tier_table.item(r, col)
                        rng = _parse_ratio_range(cell.text() if cell else '')
                        if rng is None:
                            rng = default[key]
                            tier_table.setItem(r, col, QtWidgets.QTableWidgetItem(
                                hcsc._ratio_text(*rng)))
                        entry[key] = rng
                out[tier] = entry
            return out

        # ── Blue / red side of the broad components ──────────────────────
        side_cb = QCheckBox('Keep each broad component on one side of its core '
                            '(blue/red, read from the initial guesses)', dlg)
        v.addWidget(side_cb)

        lone_row = QHBoxLayout()
        lone_row.setContentsMargins(ui_px(22), 0, 0, 0)
        lone_label = QLabel('A line with only one broad component:', dlg)
        lone_combo = QComboBox(dlg)
        for label, key in (('may sit either side', 'free'),
                           ('is blueshifted', 'blue'),
                           ('is redshifted', 'red')):
            lone_combo.addItem(label, key)
        lone_row.addWidget(lone_label); lone_row.addWidget(lone_combo); lone_row.addStretch()
        v.addLayout(lone_row)

        def _sync_side_enabled():
            for w in (lone_label, lone_combo):
                w.setEnabled(side_cb.isChecked())
            # The table drives the velocity limit, the blue/red sign, AND the
            # σ/amp ratios, so it is live whenever any of those is switched on.
            tier_table.setEnabled(vel_cb.isChecked() or side_cb.isChecked()
                                  or rel_cb.isChecked() or bounds_cb.isChecked())
        for _w in (side_cb, vel_cb, rel_cb, bounds_cb):
            _w.toggled.connect(_sync_side_enabled)

        dens_row = QHBoxLayout()
        dens_row.addWidget(QLabel('Density-sensitive doublets ([S II], [O II]):'))
        dens_group = QtWidgets.QButtonGroup(dlg)
        dens_fix = QtWidgets.QRadioButton('Fix to low-density limit', dlg)
        dens_float = QtWidgets.QRadioButton('Float (bounded)', dlg)
        dens_group.addButton(dens_fix); dens_group.addButton(dens_float)
        dens_row.addWidget(dens_fix); dens_row.addWidget(dens_float); dens_row.addStretch()
        v.addLayout(dens_row)

        balmer_row = QHBoxLayout()
        balmer_row.addWidget(QLabel('Balmer decrement (Hα/Hβ):'))
        balmer_group = QtWidgets.QButtonGroup(dlg)
        balmer_float = QtWidgets.QRadioButton('Float (measure reddening)', dlg)
        balmer_fix = QtWidgets.QRadioButton('Fix to case B (2.86)', dlg)
        balmer_group.addButton(balmer_float); balmer_group.addButton(balmer_fix)
        balmer_row.addWidget(balmer_float); balmer_row.addWidget(balmer_fix); balmer_row.addStretch()
        v.addLayout(balmer_row)

        note = QLabel(
            '[N II] 6548/6584 and [O III] 4959/5007 doublet ratios are always fixed '
            'automatically when both lines are present (set by atomic transition '
            'probabilities, not gas conditions) — not affected by these toggles.', dlg)
        note.setWordWrap(True)
        note.setStyleSheet(f'color: gray; {ui_font_css("small")}')
        v.addWidget(note)

        def _set_lone(key):
            idx = lone_combo.findData(key)
            if idx >= 0:
                lone_combo.setCurrentIndex(idx)

        def _apply_scenario_defaults():
            key = next(k for k, rb in scenario_buttons.items() if rb.isChecked())
            # Each scenario's own idea of how far a component can sit from its
            # reference; the table is a starting point, not a lock.
            _populate_tier_table(key)
            if key == 'quiescent':
                kgroup_cb.setChecked(True); ion_cb.setChecked(False)
                rel_cb.setChecked(True); bounds_cb.setChecked(True)
                dens_fix.setChecked(True); balmer_float.setChecked(True)
                side_cb.setChecked(False); _set_lone('free')
                vel_cb.setChecked(False)
            elif key == 'outflow':
                kgroup_cb.setChecked(True); ion_cb.setChecked(True)
                rel_cb.setChecked(True); bounds_cb.setChecked(True)
                dens_float.setChecked(True); balmer_float.setChecked(True)
                # The AGN case the preset is named for: the wing is the
                # approaching side of the outflow, its receding counterpart
                # obscured by the disk. A line carrying both wings still gets
                # one of each — the pairing is read from the guesses.
                side_cb.setChecked(True); _set_lone('blue')
                vel_cb.setChecked(True)
            elif key == 'shock':
                kgroup_cb.setChecked(True); ion_cb.setChecked(True)
                rel_cb.setChecked(True); bounds_cb.setChecked(True)
                dens_float.setChecked(True); balmer_float.setChecked(True)
                # Shocks are not preferentially approaching, so a lone broad
                # component stays free; a blue/red pair is still split.
                side_cb.setChecked(True); _set_lone('free')
                vel_cb.setChecked(True)
            else:  # custom
                kgroup_cb.setChecked(False); ion_cb.setChecked(False)
                rel_cb.setChecked(False); bounds_cb.setChecked(False)
                dens_fix.setChecked(True); balmer_float.setChecked(True)
                side_cb.setChecked(False); _set_lone('free')
                vel_cb.setChecked(False)
            _sync_side_enabled()

        dens_fix.setChecked(True)
        balmer_float.setChecked(True)
        for rb in scenario_buttons.values():
            rb.toggled.connect(lambda checked: _apply_scenario_defaults() if checked else None)
        _apply_scenario_defaults()

        # ── Preview / Apply ──────────────────────────────────────────────
        v.addWidget(QLabel('<b>Preview:</b>'))
        preview_box = QTextEdit(dlg)
        preview_box.setReadOnly(True)
        preview_box.setMinimumHeight(ui_px(160))
        v.addWidget(preview_box)

        state = {'plan': None, 'sig': None}

        def _current_settings():
            try:
                ip_threshold = float(ion_edit.text())
            except ValueError:
                ip_threshold = hcsc.DEFAULT_IP_THRESHOLD_EV
            scenario = next(k for k, rb in scenario_buttons.items() if rb.isChecked())
            return dict(
                scenario=scenario,
                split_ionization=ion_cb.isChecked(),
                density_mode='float' if dens_float.isChecked() else 'fix',
                balmer_mode='fix' if balmer_fix.isChecked() else 'float',
                assign_kgroups=kgroup_cb.isChecked(),
                add_relational_bounds=rel_cb.isChecked(),
                set_absolute_bounds=bounds_cb.isChecked(),
                wing_sides='split' if side_cb.isChecked() else 'free',
                lone_wing_side=lone_combo.currentData(),
                limit_velocity_offset=vel_cb.isChecked(),
                # Unreadable cells fall back to the scenario's own defaults
                # rather than dropping the constraint.
                tier_bounds=_read_tier_table(),
                redshift=_safe_float(df_obs.loc[0, 'redshift'])
                         if len(df_obs) else np.nan,
                ip_threshold=ip_threshold)

        def _preview():
            settings = _current_settings()
            line_lib = _line_library_in_wave_unit() if settings['split_ionization'] else None
            plan = hcsc.build_plan(
                df, settings['scenario'],
                split_ionization=settings['split_ionization'],
                density_mode=settings['density_mode'],
                balmer_mode=settings['balmer_mode'],
                assign_kgroups=settings['assign_kgroups'],
                add_relational_bounds=settings['add_relational_bounds'],
                set_absolute_bounds=settings['set_absolute_bounds'],
                wing_sides=settings['wing_sides'],
                lone_wing_side=settings['lone_wing_side'],
                limit_velocity_offset=settings['limit_velocity_offset'],
                tier_bounds=settings['tier_bounds'],
                redshift=settings['redshift'],
                ip_threshold=settings['ip_threshold'],
                line_library=line_lib)
            state['plan'] = plan
            state['sig'] = self._smart_constraints_model_sig()
            preview_box.setPlainText('\n'.join(plan.summary_lines))
            _sync_apply()

        def _sync_apply():
            ed = self._edit_mode()
            apply_btn.setEnabled(state['plan'] is not None and not ed)
            apply_btn.setToolTip('Disabled while editing a single spaxel (schema is locked)'
                                 if ed else 'Write the previewed constraints into the model')

        def _invalidate_preview(msg='(settings changed — click Preview to refresh)'):
            state['plan'] = None
            state['sig'] = None
            _sync_apply()
            preview_box.setPlainText(msg)

        # Stale rule: the panel stays open while the user edits the model,
        # loads a session or opens another cube. A preview computed from an
        # earlier model is dropped as soon as the model differs from it.
        def _check_stale():
            if not vw.tool_host.is_open('smart_constraints'):
                stale_timer.stop()
                return
            _sync_apply()
            if state['plan'] is not None and state['sig'] != self._smart_constraints_model_sig():
                _invalidate_preview('(the model changed since this preview — '
                                    'click Preview to recompute)')
        stale_timer = QTimer(dlg)
        stale_timer.timeout.connect(_check_stale)

        for w in (kgroup_cb, ion_cb, rel_cb, bounds_cb, dens_fix, dens_float,
                  balmer_float, balmer_fix, side_cb, vel_cb):
            w.toggled.connect(_invalidate_preview)
        for rb in scenario_buttons.values():
            rb.toggled.connect(lambda checked: _invalidate_preview() if checked else None)
        ion_edit.textChanged.connect(_invalidate_preview)
        tier_table.itemChanged.connect(_invalidate_preview)
        lone_combo.currentIndexChanged.connect(_invalidate_preview)

        def _reset_tiers():
            _populate_tier_table(next(k for k, rb in scenario_buttons.items()
                                      if rb.isChecked()))
            _invalidate_preview()
        reset_btn.clicked.connect(_reset_tiers)

        brow = QHBoxLayout()
        help_btn = QPushButton('?', dlg)
        help_btn.setFixedSize(ui_px(22), ui_px(22))
        help_btn.setToolTip('What Smart Constraints does')
        help_btn.clicked.connect(lambda: self._show_smart_constraints_help(dlg))
        preview_btn = QPushButton('Preview', dlg)
        preview_btn.clicked.connect(_preview)
        apply_btn = QPushButton('Apply', dlg)
        apply_btn.setEnabled(False)
        cancel_btn = QPushButton('Close', dlg)
        cancel_btn.clicked.connect(dlg.reject)
        brow.addWidget(help_btn); brow.addStretch()
        brow.addWidget(preview_btn); brow.addWidget(apply_btn); brow.addWidget(cancel_btn)
        v.addLayout(brow)

        def _apply():
            if state['plan'] is None or self._edit_mode():
                return
            if state['sig'] != self._smart_constraints_model_sig():
                _invalidate_preview('(the model changed since this preview — '
                                    'click Preview to recompute)')
                return
            plan = state['plan']
            self._apply_smart_constraint_plan(plan)
            # The panel stays open. Applying changed the model, so this plan
            # is spent: the next Apply needs a fresh Preview.
            _invalidate_preview('✓ Applied to the model.\n\n' + '\n'.join(plan.summary_lines)
                                + '\n\n(click Preview to recompute against the updated model)')
        apply_btn.clicked.connect(_apply)

        _invalidate_preview()
        stale_timer.start(1000)
        vw.tool_host.adopt('smart_constraints', dlg, 'Smart Constraints')

    def _apply_smart_constraint_plan(self, plan):
        """Write a HyperCube_SmartConstraints.SmartConstraintPlan into the
        global df (bounds, doublet/relational constraints, then K-groups
        last so kinematic ties take precedence in the 5-constraint-slot
        list), then refresh the Fit Parameters panel."""
        global df
        for lid, updates in plan.bound_updates.items():
            for col, value in updates.items():
                df.loc[df['Line_ID'] == lid, col] = value
        for line_name, additions in plan.constraint_additions.items():
            self._rewrite_smart_constraints(line_name, add=additions)
        if plan.kgroup_assignments:
            # Smart Constraints rebuilds the grouping from scratch, so any
            # hand-picked anchor belonged to the grouping it replaces; leaving
            # the flags would silently hand the new groups an anchor nobody
            # chose for them.
            if 'kgroup_ref' in df.columns:
                df['kgroup_ref'] = False
            for lid, group in plan.kgroup_assignments.items():
                df.loc[df['Line_ID'] == lid, 'kgroup'] = group
            self._sync_kgroup_constraints()

        x, y = None, None
        vw = self.viewer_window
        if vw is not None and getattr(vw, 'current_spaxel', None) is not None:
            x, y = int(vw.current_spaxel[0]), int(vw.current_spaxel[1])
        self.rebuild_fit_panel(show_fit=False, x=x, y=y)

    def _show_smart_constraints_help(self, parent):
        text = (
            "<b>Smart Constraints</b><br><br>"
            "Auto-fills the same K-group / constraint / bound fields you'd "
            "otherwise set line-by-line in the Edit Line dialog, for every "
            "line in the model at once:<br><br>"
            "&nbsp;&nbsp;• <b>K-groups</b> — core (narrowest of each "
            "rest-wavelength group) → K1; broader partners → K2, split further "
            "across K2–K5 by ionization potential and by blue/red side, since "
            "one K-group means one shared velocity.<br>"
            "&nbsp;&nbsp;• <b>Atomic-fixed doublets</b> — [N II] 6548/6584 "
            "and [O III] 4959/5007 flux ratios, always fixed when both "
            "lines are present.<br>"
            "&nbsp;&nbsp;• <b>Density-sensitive doublets</b> — [S II] "
            "6716/6731, [O II] 3726/3729: fixed to the low-density limit, "
            "or floated within the physical range.<br>"
            "&nbsp;&nbsp;• <b>Balmer decrement</b> — Hα/Hβ, floated to "
            "measure reddening, or fixed to case B (2.86).<br>"
            "&nbsp;&nbsp;• <b>Per-component bounds table</b> — one row per "
            "component tier present in the model (primary = narrowest of each "
            "rest-wavelength group, then secondary, tertiary, …). Editing a row "
            "sets <i>every</i> line of that tier at once, which is the point of "
            "doing it here rather than line-by-line in the Fit Parameters "
            "panel:<br>"
            "&nbsp;&nbsp;&nbsp;&nbsp;– <i>Velocity ± km/s</i> — for the primary "
            "row, how far its velocity may stray from <b>systemic</b> "
            "(rest × 1+z, from the Source z field); for every other row, how far "
            "that component may sit from its own primary counterpart. This "
            "<i>replaces</i> the absolute centroid window on the lines it "
            "touches — a constrained centroid is an expression, and lmfit does "
            "not apply bounds to expressions.<br>"
            "&nbsp;&nbsp;&nbsp;&nbsp;– <i>σ / σ_primary</i> and "
            "<i>amp / amp_primary</i> — allowed ranges written "
            "<tt>lo..hi</tt> (<tt>inf</tt> allowed). The defaults "
            "<tt>1..inf</tt> and <tt>0..1</tt> are the old "
            "\"broader and fainter than its core\" bounds; narrow them to say "
            "something stronger, e.g. <tt>2..4</tt> for \"every secondary is "
            "2–4× the core's width\".<br>"
            "&nbsp;&nbsp;&nbsp;&nbsp;<i>Reset to scenario defaults</i> restores "
            "the whole table; an unreadable cell is repaired to its default "
            "when you Preview.<br>"
            "&nbsp;&nbsp;• <b>Blue/red side</b> — each broad component is held "
            "on one side of its core (the same Δv limit, but signed). "
            "A line with two broad components gets one of each, with "
            "the pairing read from your initial centroid guesses; seed them "
            "apart to say which is which. A line with only one broad component "
            "has no pair to read, so the dropdown decides: free, blueshifted "
            "or redshifted.<br>"
            "&nbsp;&nbsp;• <b>Absolute bounds</b> — per-scenario sigma windows, "
            "and the velocity windows from the table above (km/s).<br><br>"
            "Re-running Smart Constraints replaces its own previous output "
            "(picking a new scenario, toggling options) without touching "
            "constraints you typed by hand in the Edit Line dialog."
        )
        # Same scrolling treatment as the Rectify help: this text is long
        # enough to run off the bottom of the screen if laid out at full height.
        self._show_scrollable_help(parent, 'Smart Constraints — Help', text)

    def open_stellar_templates(self):
        """Open the Stellar Templates window for the current spaxel; on Accept,
        run pPXF and create/replace a stellar continuum region."""
        try:
            self._open_stellar_templates_impl()
        except Exception as e:
            import traceback
            traceback.print_exc()
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.critical(None, 'Stellar Fit', f'{type(e).__name__}: {e}')

    def _open_stellar_templates_impl(self):
        from PyQt5.QtWidgets import QMessageBox
        vw = self.viewer_window
        if hcppxf is None:
            QMessageBox.warning(self, 'Stellar Fit',
                                'pPXF is not available (pip install ppxf).')
            return
        if FITS_DATA is None or vw.current_spaxel is None:
            QMessageBox.warning(self, 'Stellar Fit',
                                'Open a cube and select a spaxel first.')
            return
        libs = hcppxf.list_libraries()
        if not libs:
            QMessageBox.warning(self, 'Stellar Fit', 'No template libraries found.')
            return

        z = _safe_float(df_obs.loc[0, 'redshift']) if len(df_obs) else np.nan
        z = 0.0 if not np.isfinite(z) else z
        lam_lo, lam_hi = float(np.nanmin(wavelengths)), float(np.nanmax(wavelengths))

        dlg = QDialog(self)
        dlg.setWindowTitle('Stellar Templates (pPXF)')
        v = QVBoxLayout(dlg)

        v.addWidget(QLabel('Template library:'))
        combo = QtWidgets.QComboBox()
        names = list(libs.keys())
        for nm in names:
            combo.addItem(f"{libs[nm]['label']}  ({libs[nm]['n_files']} spectra)", nm)
        v.addWidget(combo)
        info = QLabel(''); info.setStyleSheet(f'color: gray; {ui_font_css("small")}')
        info.setWordWrap(True)
        v.addWidget(info)

        def _update_info():
            m = libs[names[combo.currentIndex()]]
            cov = (f"{m.get('lam_min',0):.0f}–{m.get('lam_max',0):.0f} Å"
                   if m.get('lam_min') else '—')
            rlo, rhi = lam_lo / (1 + z), lam_hi / (1 + z)
            covered = (m.get('lam_min') is not None
                       and m['lam_min'] <= rlo and m['lam_max'] >= rhi)
            flag = '' if covered else '   ⚠ data extends beyond template coverage'
            info.setText(
                f"{m['note']}\nTemplate coverage: {cov}   FWHM ≈ {m['fwhm']} Å\n"
                f"Data observed: {lam_lo:.0f}–{lam_hi:.0f} Å   (z = {z:g})\n"
                f"Data rest-frame: {rlo:.0f}–{rhi:.0f} Å{flag}")
        combo.currentIndexChanged.connect(_update_info); _update_info()

        # Fit range (observed Å)
        rrow = QHBoxLayout(); rrow.addWidget(QLabel('Fit range (Å):'))
        e1 = QLineEdit(f"{lam_lo:.1f}"); e2 = QLineEdit(f"{lam_hi:.1f}")
        rrow.addWidget(e1); rrow.addWidget(QLabel('to')); rrow.addWidget(e2)
        v.addLayout(rrow)

        # Moments / polynomials / sigma
        orow = QHBoxLayout()
        orow.addWidget(QLabel('Moments:'))
        mom = QtWidgets.QComboBox(); mom.addItems(['2  (V, σ)', '4  (V, σ, h3, h4)'])
        orow.addWidget(mom)
        orow.addWidget(QLabel('add. degree:'))
        adeg = QtWidgets.QSpinBox(); adeg.setRange(-1, 20); adeg.setValue(-1)
        orow.addWidget(adeg)
        orow.addWidget(QLabel('mult. degree:'))
        mdeg = QtWidgets.QSpinBox(); mdeg.setRange(0, 20); mdeg.setValue(10)
        orow.addWidget(mdeg)
        v.addLayout(orow)

        srow = QHBoxLayout()
        srow.addWidget(QLabel('σ guess (km/s):'))
        sig = QtWidgets.QDoubleSpinBox(); sig.setRange(10, 1000); sig.setValue(150)
        srow.addWidget(sig)
        maskcb = QtWidgets.QCheckBox('Mask emission lines'); maskcb.setChecked(True)
        srow.addWidget(maskcb); srow.addStretch()
        v.addLayout(srow)

        brow = QHBoxLayout(); ok = QPushButton('Fit'); ok.setDefault(True)
        cancel = QPushButton('Cancel')
        brow.addStretch(); brow.addWidget(cancel); brow.addWidget(ok); v.addLayout(brow)
        cancel.clicked.connect(dlg.reject)

        def _accept():
            try:
                r0, r1 = float(e1.text()), float(e2.text())
            except ValueError:
                QMessageBox.warning(dlg, 'Stellar Fit', 'Invalid fit range.'); return
            dlg._settings = dict(
                library=names[combo.currentIndex()], fit_range=(min(r0, r1), max(r0, r1)),
                moments=(4 if mom.currentIndex() == 1 else 2),
                degree=int(adeg.value()), mdegree=int(mdeg.value()),
                sigma_guess=float(sig.value()), mask_lines=maskcb.isChecked())
            dlg.accept()
        ok.clicked.connect(_accept)

        if dlg.exec_() != QDialog.Accepted:
            return
        self._fit_stellar_for_spaxel(dlg._settings)

    def _fit_stellar_for_spaxel(self, settings, target_rid=None):
        """Run pPXF on the current spaxel and write a stellar continuum region.
        target_rid=None appends a new region; otherwise the given region is refit."""
        global df_cont, STELLAR_CACHE, _STELLAR_LIBS
        from PyQt5.QtWidgets import QMessageBox, QApplication
        vw = self.viewer_window
        cx, cy = int(vw.current_spaxel[0]), int(vw.current_spaxel[1])
        spectrum = np.nan_to_num(vw.get_spectrum_at_spaxel(cx, cy))
        z = _safe_float(df_obs.loc[0, 'redshift']) if len(df_obs) else 0.0
        z = 0.0 if not np.isfinite(z) else z
        R = resolving_power_for_templates()
        fit_range = settings['fit_range']

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            velscale, lam_rest = hcppxf.galaxy_velscale(wavelengths, z, fit_range)
            lib = _STELLAR_LIBS.get(settings['library'])
            if lib is None:
                lib = hcppxf.TemplateLibrary(settings['library']).load()
                _STELLAR_LIBS[settings['library']] = lib
            lib.prepare(velscale, R, lam_rest)
            mask = ()
            if settings['mask_lines'] and len(df) > 0 and 'Centroid_0' in df.columns:
                mask = df['Centroid_0'].astype(float).to_numpy()
            res = hcppxf.fit_stellar(
                spectrum, wavelengths, z, R, lib, fit_range=fit_range,
                mask_centroids=mask, moments=settings['moments'],
                degree=settings['degree'], mdegree=settings['mdegree'],
                sigma_guess=settings['sigma_guess'], velscale=velscale)
        finally:
            QApplication.restoreOverrideCursor()

        rid = self._write_stellar_region(settings, res, fit_range, target_rid=target_rid)
        STELLAR_CACHE[(cx, cy, int(rid))] = res['cache']
        STELLAR_BASELINES.pop((cx, cy, int(rid)), None)   # refit supersedes the stored one
        # Clear any previous model curves so a re-fit doesn't leave stale ones.
        for ln in vw.spectrum_ax.lines[:]:
            if ln.get_label() != '_child0':
                try: ln.remove()
                except ValueError: pass
        vw.gaussian_component_lines.clear()
        if 'lineactor' in df_cont.columns:
            df_cont['lineactor'] = None
        self.rebuild_fit_panel(show_fit=False, x=cx, y=cy)
        # Redraw EVERY region's overlay (all stellar baselines + any line regions),
        # not just the new one — the clear above dropped all lineactors, so redrawing
        # only `rid` would make previously-drawn stellar templates disappear and
        # leave their lineactor None (which then breaks Gaussian placement on them).
        for _rid in df_cont['region_ID'].astype(int).unique():
            vw.rebuild_plot(int(_rid), from_file=True, show_init=True, show_fit=False, x=cx, y=cy)
        vw.spectrum_canvas.draw_idle()
        vw._mark_init_guess_spaxel()
        print(f"Stellar fit ({settings['library']}) spaxel ({cx},{cy}): "
              f"V={res['V']:.1f}  σ={res['sigma']:.1f}  χ²/dof={res['chi2']:.2f}")

    def _write_stellar_region(self, settings, res, fit_range, target_rid=None):
        """Write a stellar continuum region to df_cont and return its region_ID.

        target_rid is None  → append a NEW stellar region (so several stellar
                              templates can coexist on their own ranges, like
                              linear/poly/spline regions).
        target_rid given    → update that existing region in place (Refit Stellar).
        """
        global df_cont
        for col, default in _STELLAR_COLS.items():
            if col not in df_cont.columns:
                df_cont[col] = default
        vals = {
            'Continuum Name': 'Stellar', 'x1': round(fit_range[0], 2),
            'x2': round(fit_range[1], 2), 'Slope_0': np.nan, 'Intercept_0': np.nan,
            'Slope_fit': np.nan, 'Intercept_fit': np.nan, 'cont_type': 'stellar',
            'knots_x': [], 'knots_y_0': [], 'knots_y_fit': [], 'poly_degree': np.nan,
            'poly_coef_0': [], 'poly_coef_fit': [], 'lineactor': None,
            'stellar_library': settings['library'], 'stellar_V_0': res['V'],
            'stellar_sigma_0': res['sigma'], 'stellar_h3_0': res['h3'],
            'stellar_h4_0': res['h4'], 'stellar_scale_0': res['scale'],
            'stellar_V_fit': res['V'], 'stellar_sigma_fit': res['sigma'],
            'stellar_h3_fit': res['h3'], 'stellar_h4_fit': res['h4'],
            'stellar_scale_fit': res['scale'], 'stellar_moments': settings['moments'],
            'stellar_chi2': res['chi2'],
        }
        # Refit: update the targeted region in place.
        if target_rid is not None:
            match = df_cont.index[np.int64(df_cont['region_ID']) == np.int64(target_rid)]
            if len(match) > 0:
                idx = match[0]
                for k, val in vals.items():
                    df_cont.at[idx, k] = val
                return int(np.int64(target_rid))
        # Otherwise append a brand-new stellar region. Use max+1 (not len) so the
        # id stays unique even after regions have been deleted (ids aren't renumbered).
        rid = (int(np.int64(df_cont['region_ID']).max()) + 1
               if len(df_cont) and 'region_ID' in df_cont.columns else 0)
        vals['region_ID'] = rid
        # Column-dict construction wraps list/None values as single object cells.
        df_new = pd.DataFrame({k: [v] for k, v in vals.items()})
        # Preserve the canonical column order (region_ID stays at its usual index)
        # even when df_cont started empty — add_continuum_buttons relies on it.
        df_new = df_new.reindex(columns=df_cont.columns)
        df_cont = df_new if len(df_cont) == 0 else pd.concat([df_cont, df_new], ignore_index=True)
        return int(rid)

    def _refit_stellar_region(self, regionID):
        """Re-run pPXF for the current spaxel using this region's stored settings."""
        global df_cont
        reg = df_cont.loc[np.int64(df_cont['region_ID']) == np.int64(regionID)]
        if len(reg) == 0:
            return
        r = reg.iloc[0]
        settings = dict(
            library=str(r.get('stellar_library', '') or
                        next(iter(hcppxf.list_libraries()), '')),
            fit_range=(float(r['x1']), float(r['x2'])),
            moments=int(r['stellar_moments']) if pd.notna(r.get('stellar_moments')) else 2,
            degree=-1, mdegree=10, sigma_guess=150.0, mask_lines=True)
        self._fit_stellar_for_spaxel(settings, target_rid=int(np.int64(regionID)))

    def fit_stellar_cube(self):
        try:
            self._fit_stellar_cube_impl()
        except Exception as e:
            import traceback
            traceback.print_exc()
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.critical(None, 'Stellar Cube Fit', f'{type(e).__name__}: {e}')

    # ── Shared cube-fit progress + cancel ────────────────────────────────────
    def _cancel_running_fit(self):
        self._fit_cancelled = True
        self.fit_progress_label.setText('Cancelling…')

    def _begin_progress(self, total, label):
        from PyQt5.QtWidgets import QApplication
        self._fit_cancelled = False
        self.fit_progress_bar.setRange(0, max(int(total), 1))
        self.fit_progress_bar.setValue(0)
        self.fit_progress_label.setText(f"{label} 0 / {total}")
        self.fit_progress_frame.setVisible(True)
        QApplication.processEvents()

    def _update_progress(self, done, text):
        from PyQt5.QtWidgets import QApplication
        self.fit_progress_bar.setValue(int(done))
        self.fit_progress_label.setText(text)
        QApplication.processEvents()

    def _end_progress(self):
        self.fit_progress_frame.setVisible(False)

    # ── Cube-fit parallelism ────────────────────────────────────────────────
    def _fit_worker_count(self):
        """Number of parallel fit-worker processes (1 = serial). Reads the
        'Cores' spinbox if present, else defaults to CPU-1."""
        default = HyperCube_fit.default_workers()
        spin = getattr(self, '_cores_spin', None)
        try:
            return int(spin.value()) if spin is not None else default
        except Exception:
            return default

    # ── CiK learned prior (HyperCube_prior; CiK_Spec §8) ───────────────────
    def _refresh_cik_prior_control(self):
        """Grey the CiK control unless torch + a bundle are present; tooltip says which."""
        import HyperCube_prior
        ok, why = HyperCube_prior.available()
        man = None
        if ok and (HyperCube_prior.DEFAULT_BUNDLE/'manifest.json').exists():
            import json as _json
            man = _json.loads((HyperCube_prior.DEFAULT_BUNDLE/'manifest.json').read_text())
        elif ok:
            why = f'No CiK model bundle at {HyperCube_prior.DEFAULT_BUNDLE}'
        enabled = ok and man is not None
        self.cik_prior_checkbox.setEnabled(enabled)
        self.cik_lambda_spin.setEnabled(enabled)
        if not enabled:
            self.cik_prior_checkbox.setToolTip(why)
            return
        gates = man.get('gates') or {}
        verdicts = ', '.join(f"{k}: {v['verdict']}" for k, v in gates.items()) or 'not run'
        self.cik_prior_checkbox.setToolTip(
            f"CiK learned context prior — EXPERIMENTAL ({man['regime']} v{man['version']}).\n"
            f"Adds −2λ·ln p(M(θ)|C) to every cube fit: a spectrum prior conditioned on each\n"
            f"spaxel's neighbourhood. Encodes the cube once before fitting.\n"
            f"Needs fit windows covering rest {man['basis']['start_A']:.0f}–{man['basis']['stop_A']:.0f} Å and a noise model.\n"
            f"Release gate: {verdicts} (same-generator held-out cubes; not yet a release).")

    def _on_cik_prior_toggled(self, checked):
        if not checked:
            return
        import HyperCube_prior
        try:
            HyperCube_prior.load_bundle()  # runs the bundle's self-test once
        except Exception as e:
            QMessageBox.warning(self, 'CiK prior', f'The CiK prior cannot be used:\n{e}')
            self.cik_prior_checkbox.setChecked(False)

    def _cik_prior_spec(self, z, status_label, params=None, gated=None):
        """Encode the cube (once per fit) and return the kernel's prior spec, or None.

        Bundles whose context includes the neighbours' fits first run an ordinary
        (prior-off) fit of the gated spaxels; that pass is only used as context."""
        if not (getattr(self, 'cik_prior_checkbox', None) and self.cik_prior_checkbox.isChecked()):
            return None
        if self.viewer_window.is_1d_spectrum:
            return None
        from PyQt5.QtWidgets import QApplication
        import HyperCube_prior
        bundle = HyperCube_prior.load_bundle()
        R = resolving_power_for_templates()
        windows = [(float(r['x1']), float(r['x2'])) for _, r in df_cont.iterrows()]
        def _progress(done, tot):
            status_label.setText(f'Encoding cube context… {done} / {tot}')
            QApplication.processEvents()
        first = None
        if bundle.needs_first_pass and params is not None and gated:
            status_label.setText(f'CiK: ordinary first pass of {len(gated)} spaxels (context)…')
            QApplication.processEvents()
            xs = np.array([ij[0] for ij in gated]); ys = np.array([ij[1] for ij in gated])
            err = ERROR_CUBE if (ERROR_CUBE is not None and ERROR_CUBE.shape == FITS_DATA.shape) else None
            first, _ = HyperCube_fit.run_pool(
                cube=FITS_DATA, wavelengths=wavelengths, params=params,
                df=df.drop(columns=['curveactor'], errors='ignore').copy(),
                df_cont=df_cont.drop(columns=['lineactor'], errors='ignore').copy(),
                z=z, R=R, gated=gated, radec=(np.zeros(len(gated)), np.zeros(len(gated))),
                n_workers=max(1, self._fit_worker_count()), err_cube=err,
                sigma_label=(noise_source_label() if err is not None else None),
                sequential=bool(getattr(self, '_sequential_fit', False)), max_nfev=512)
        cmap = bundle.encode_cube(FITS_DATA, wavelengths, z, R, progress=_progress, first_pass=first)
        spec = bundle.prior_spec(cmap, wavelengths, z, R, lam=self.cik_lambda_spin.value(),
                                 windows=windows)
        self._cik_context_map = cmap
        n_ood = int(cmap.ood.sum())
        print(f'CiK prior {bundle.version}: λ={spec["lam"]:g}, context encoded for '
              f'{cmap.C.shape[0]*cmap.C.shape[1]} spaxels, {n_ood} flagged out-of-distribution')
        return spec

    def _fit_cube_serial(self, gated, params, z, progress_bar, status_label, total,
                         seed_vel=None, prior_spec=None):
        """Serial per-spaxel fit over `gated` spaxels (the fallback path and the
        correctness oracle). Returns the list of stellar-kinematics rows; line
        rows are appended to the global fit_results by fit_spaxel.

        `seed_vel` (km/s per `gated` spaxel, NaN = none) shifts each spaxel's
        line centroids exactly as the parallel path does."""
        from PyQt5.QtWidgets import QApplication
        _stellar_preps = self._stellar_cube_prep()
        STELLAR_BASELINES.clear()   # this path refills STELLAR_CACHE instead
        _stellar_rows, done = [], 0
        for k, (i, j) in enumerate(gated):
            if self._fit_cancelled:
                break
            if self.fit_progress_frame.isVisible() and psutil.virtual_memory().percent > 80:
                QApplication.processEvents()
            self.viewer_window.current_spaxel = (i, j)
            for _prep in _stellar_preps:
                _srow = self._stellar_fit_one(i, j, _prep)
                if _srow is not None:
                    _stellar_rows.append(_srow)
            _p = params
            if seed_vel is not None and np.isfinite(seed_vel[k]) and seed_vel[k] != 0.0:
                _p = HyperCube_fit.shift_line_centroids(params, seed_vel[k])
            _prior = None
            if prior_spec is not None:
                import HyperCube_prior
                _prior = HyperCube_prior.spaxel_prior(prior_spec, i, j)
            self.fit_spaxel(z, max_nfev=512, params_to_use=_p, prior=_prior)
            done += 1
            progress_bar.setValue(done)
            status_label.setText(f"Fitting spaxel {done} / {total}")
            QApplication.processEvents()
            if done % 500 == 0 and psutil.virtual_memory().percent > 80:
                gc.collect()
        return _stellar_rows

    def _fit_cube_parallel(self, gated, params, z, n_regions, n_lines, n_workers,
                           progress_bar, status_label, total, seed_vel=None, prior_spec=None):
        """Fit `gated` spaxels across `n_workers` processes. Line rows are
        appended to the global fit_results; returns the stellar-kinematics rows.

        The cube is shared read-only via shared memory; the constant context
        (params, df/df_cont, model spec, stellar specs) is pickled once per
        worker. Workers compute each spaxel's stellar fit + baseline and the
        full line fit, returning only small row dicts (kinematics-only — no
        per-spaxel optimal templates; those recompute lazily on view)."""
        global fit_results
        from PyQt5.QtWidgets import QApplication

        stellar_specs, stellar_mask = [], None
        if 'cont_type' in df_cont.columns:
            for _, r in df_cont[df_cont['cont_type'] == 'stellar'].iterrows():
                stellar_specs.append(dict(rid=int(r['region_ID']),
                                          library=str(r.get('stellar_library', '')),
                                          fit_range=(float(r['x1']), float(r['x2'])),
                                          moments=int(r.get('stellar_moments', 2) or 2)))
            if stellar_specs:
                stellar_mask = df['Centroid_0'].to_numpy()

        # Precompute RA/Dec here so the WCS never enters a worker.
        xs = np.array([ij[0] for ij in gated])
        ys = np.array([ij[1] for ij in gated])
        try:
            ras, decs = self.viewer_window.pixel_to_ra_dec(xs, ys)
            ras = np.atleast_1d(ras); decs = np.atleast_1d(decs)
        except Exception:
            ras = np.full(len(gated), np.nan); decs = np.full(len(gated), np.nan)

        def _progress(done, total_):
            progress_bar.setValue(done)
            status_label.setText(f"Fitting spaxel {done} / {total_}")
            QApplication.processEvents()

        err = ERROR_CUBE if (ERROR_CUBE is not None
                             and ERROR_CUBE.shape == FITS_DATA.shape) else None
        line_rows, _stellar_rows = HyperCube_fit.run_pool(
            cube=FITS_DATA, wavelengths=wavelengths, params=params,
            # Matplotlib artists are unpicklable; drop them before shipping.
            df=df.drop(columns=['curveactor'], errors='ignore').copy(),
            df_cont=df_cont.drop(columns=['lineactor'], errors='ignore').copy(),
            z=z, R=resolving_power_for_templates(), gated=gated, radec=(ras, decs),
            n_workers=n_workers, err_cube=err,
            sigma_label=(noise_source_label() if err is not None else None),
            sequential=bool(getattr(self, '_sequential_fit', False)),
            max_nfev=512, stellar_specs=stellar_specs, stellar_mask=stellar_mask,
            progress_cb=_progress, is_cancelled=lambda: self._fit_cancelled,
            seed_vel=seed_vel, prior_spec=prior_spec, keep_stellar_baselines=True)
        fit_results.extend(line_rows)
        # This fit's subtracted stellar baselines: the hover overlay draws these
        # instead of re-running pPXF per spaxel. Kept out of df_stellar.
        STELLAR_BASELINES.clear()
        for _s in _stellar_rows:
            _b = _s.pop(HyperCube_fit.STELLAR_BASELINE_KEY, None)
            if _b is not None:
                STELLAR_BASELINES[(int(_s['spaxel_x']), int(_s['spaxel_y']), int(_s['region_ID']))] = _b
        return _stellar_rows

    def _velocity_seeds(self, gated, params, z, status_label):
        """Per-spaxel velocity seeds (km/s, aligned with `gated`) for a cube fit,
        or None if they could not be built — the fit then runs unseeded, and the
        console says so rather than letting it pass for a seeded run."""
        from PyQt5.QtWidgets import QApplication
        status_label.setText(f'Measuring velocity seeds for {len(gated)} spaxels…')
        QApplication.processEvents()
        err = ERROR_CUBE if (ERROR_CUBE is not None
                             and ERROR_CUBE.shape == FITS_DATA.shape) else None
        try:
            res = hcvs.build_seeds(
                FITS_DATA, wavelengths, gated, params,
                df.drop(columns=['curveactor'], errors='ignore').copy(),
                df_cont.drop(columns=['lineactor'], errors='ignore').copy(),
                float(z), err_cube=err,
                sigma_label=(noise_source_label() if err is not None else None),
                max_nfev=512, sequential=bool(getattr(self, '_sequential_fit', False)))
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f'Velocity seeds failed ({type(e).__name__}: {e}); '
                  f'fitting WITHOUT seeds.')
            self._last_velocity_seeds = None
            return None
        self._last_velocity_seeds = res
        print(f'{res.describe()} ({res.seconds:.1f} s)')
        return [float(res.seed[j, i]) for (i, j) in gated]

    def _stellar_cube_prep(self):
        """Prepare a per-spaxel stellar fit across the cube. Returns a LIST of
        prep dicts (one per stellar region, each carrying its own region_ID/lib/
        velscale/fit_range/moments), or [] if there is no stellar region /
        pPXF is unavailable."""
        if hcppxf is None or FITS_DATA is None:
            return []
        sreg = (df_cont[df_cont['cont_type'] == 'stellar']
                if isinstance(df_cont, pd.DataFrame) and 'cont_type' in df_cont.columns
                else None)
        if sreg is None or len(sreg) == 0:
            return []
        z = _safe_float(df_obs.loc[0, 'redshift']) if len(df_obs) else 0.0
        z = 0.0 if not np.isfinite(z) else z
        R = resolving_power_for_templates()
        mask = (df['Centroid_0'].astype(float).to_numpy()
                if len(df) > 0 and 'Centroid_0' in df.columns else ())
        preps = []
        for _, r in sreg.iterrows():
            library = str(r['stellar_library'])
            fit_range = (float(r['x1']), float(r['x2']))
            moments = int(r['stellar_moments']) if pd.notna(r.get('stellar_moments')) else 2
            velscale, lam_rest = hcppxf.galaxy_velscale(wavelengths, z, fit_range)
            lib = _STELLAR_LIBS.get(library) or hcppxf.TemplateLibrary(library).load()
            _STELLAR_LIBS[library] = lib
            lib.prepare(velscale, R, lam_rest)
            preps.append(dict(rid=int(np.int64(r['region_ID'])), lib=lib,
                              velscale=velscale, z=z, R=R, mask=mask,
                              moments=moments, fit_range=fit_range, library=library))
        return preps

    def _stellar_fit_one(self, i, j, prep):
        """pPXF for one spaxel; caches the optimal template and returns a
        df_stellar row dict (or None on failure)."""
        global STELLAR_CACHE
        vw = self.viewer_window
        flux = np.nan_to_num(vw.get_spectrum_at_spaxel(i, j))
        try:
            res = hcppxf.fit_stellar(
                flux, wavelengths, prep['z'], prep['R'], prep['lib'],
                fit_range=prep['fit_range'], mask_centroids=prep['mask'],
                moments=prep['moments'], degree=-1, mdegree=10,
                sigma_guess=150.0, velscale=prep['velscale'])
        except Exception:
            return None
        STELLAR_CACHE[(i, j, int(prep['rid']))] = res['cache']
        STELLAR_BASELINES.pop((i, j, int(prep['rid'])), None)
        try:
            ra, dec = vw.pixel_to_ra_dec(i, j)
        except Exception:
            ra, dec = np.nan, np.nan
        return {'spaxel_x': i, 'spaxel_y': j, 'region_ID': int(prep['rid']),
                'RA': float(ra), 'Dec': float(dec),
                'stellar_V': res['V'], 'stellar_sigma': res['sigma'],
                'stellar_h3': res['h3'], 'stellar_h4': res['h4'],
                'stellar_scale': res['scale'], 'stellar_chi2': res['chi2'],
                'success': True}

    def _fit_stellar_cube_impl(self):
        """Run pPXF on every SNR-gated spaxel and fill df_stellar + STELLAR_CACHE
        (stellar kinematics only — no emission lines)."""
        global df_stellar
        from PyQt5.QtWidgets import QMessageBox, QApplication
        preps = self._stellar_cube_prep()
        if not preps:
            QMessageBox.warning(self, 'Stellar Cube Fit',
                                'Add a stellar template to a spaxel first.')
            return
        nx, ny = FITS_DATA.shape[2], FITS_DATA.shape[1]
        _gate = self.fit_gate()
        nspax = int(np.sum(_gate)) if _gate is not None else nx * ny
        total = nspax * len(preps)
        self._begin_progress(total, 'Stellar fit')

        rows, done = [], 0
        for i in range(nx):
            for j in range(ny):
                if self._fit_cancelled:
                    break
                if not self._gate_allows(_gate, i, j):
                    continue
                for prep in preps:
                    row = self._stellar_fit_one(i, j, prep)
                    done += 1
                    if row is not None:
                        rows.append(row)
                    if done % 10 == 0:
                        self._update_progress(done, f"Stellar fit {done} / {total}")
            if self._fit_cancelled:
                break

        df_stellar = pd.DataFrame(rows)
        self._end_progress()
        print(f"Stellar cube fit: {len(df_stellar)} spaxels"
              f"{' (cancelled)' if self._fit_cancelled else ''}.")
        if len(df_stellar) == 0:
            QMessageBox.information(self, 'Stellar Cube Fit', 'No spaxels fit.')

    def _current_stellar_kin(self, rid=None):
        """(V, σ) for the current spaxel's stellar region `rid`, from its cache,
        df_stellar, else NaN."""
        vw = self.viewer_window
        if vw is None or vw.current_spaxel is None:
            return np.nan, np.nan
        x, y = int(vw.current_spaxel[0]), int(vw.current_spaxel[1])
        if rid is not None:
            cache = STELLAR_CACHE.get((x, y, int(rid)))
            if cache is not None and 'V' in cache:
                return _safe_float(cache.get('V')), _safe_float(cache.get('sigma'))
        if isinstance(df_stellar, pd.DataFrame) and len(df_stellar) and 'spaxel_x' in df_stellar.columns:
            sr = df_stellar[(df_stellar['spaxel_x'] == x) & (df_stellar['spaxel_y'] == y)]
            if rid is not None and 'region_ID' in df_stellar.columns:
                sr = sr[sr['region_ID'] == int(rid)]
            if len(sr):
                return _safe_float(sr.iloc[0].get('stellar_V')), _safe_float(sr.iloc[0].get('stellar_sigma'))
        return np.nan, np.nan

    def _refresh_stellar_map_buttons(self):
        """Update the V/σ map button faces to the current spaxel's best-fit
        values (called on cursor move so they track the hovered spaxel)."""
        if 'cont_type' not in df_cont.columns:
            return
        for rid in df_cont.loc[df_cont['cont_type'] == 'stellar', 'region_ID']:
            rid = int(np.int64(rid))
            cur_V, cur_sig = self._current_stellar_kin(rid)
            b = self.buttons_dict.get((rid, 'stellar~vmap'))
            if b is not None:
                b.setText(_fmt(cur_V))
            b = self.buttons_dict.get((rid, 'stellar~smap'))
            if b is not None:
                b.setText(_fmt(cur_sig))

    def _stellar_map(self, col, rid=None):
        """Display a per-spaxel stellar map (e.g. stellar_V / stellar_sigma) for
        stellar region `rid` (None = all rows, for back-compat)."""
        from PyQt5.QtWidgets import QMessageBox
        if not isinstance(df_stellar, pd.DataFrame) or len(df_stellar) == 0:
            QMessageBox.information(self, 'Stellar Map',
                                    'Run "Fit Stellar (Cube)" first.')
            return
        rows = df_stellar
        if rid is not None and 'region_ID' in df_stellar.columns:
            rows = df_stellar[df_stellar['region_ID'] == int(rid)]
        if len(rows) == 0:
            QMessageBox.information(self, 'Stellar Map',
                                    'No stellar fit for this region yet.')
            return
        ny, nx = FITS_DATA.shape[1], FITS_DATA.shape[2]
        arr = np.full((ny, nx), np.nan)
        for _, row in rows.iterrows():
            arr[int(row['spaxel_y']), int(row['spaxel_x'])] = _safe_float(row.get(col))
        cmap = 'bwr' if col == 'stellar_V' else 'plasma'
        self.viewer_window.draw_image(arr, cmap=cmap, scale='linear', from_fits=False)


    def fit_single_spaxel(self):
        try:
            self._fit_single_spaxel_impl()
        except Exception as e:
            import traceback
            traceback.print_exc()
            from PyQt5.QtWidgets import QMessageBox
            QMessageBox.critical(None, 'Fit Error',
                f'Fit failed for spaxel {self.viewer_window.current_spaxel}:\n\n'
                f'{type(e).__name__}: {e}')

    def _fit_single_spaxel_impl(self):
        global df, df_cont, df_fit, df_obs, fit_results, piecewise_model, line, viewing_fit
        global base_df_cont, base_df, spaxel_overrides

        # A 1D spectrum has no spaxel grid; treat it as the single spaxel (0, 0)
        # so the single-spaxel fit path works without a prior image click.
        vw = self.viewer_window
        if vw.current_spaxel is None and vw.is_1d_spectrum:
            vw.current_spaxel = (0, 0)

        # Capture the base template lazily so lock-to-load works afterwards.
        if base_df_cont is None:
            base_df_cont = df_cont.copy(deep=True)
            base_df = df.copy(deep=True)
            if 'lineactor' in base_df_cont.columns:
                base_df_cont['lineactor'] = None
            if 'curveactor' in base_df.columns:
                base_df['curveactor'] = None

        if df_obs['redshift'].item() == '':
            z = 0
        else:
            z = df_obs['redshift'].item()

        # Same builder as the cube path (HyperCube_fit.build_params) — these
        # two were near-duplicates that had already drifted apart.
        params, Nregions, Nlines, df = HyperCube_fit.build_params(
            df, df_cont, z,
            velocity_updater=update_constraints_with_velocity,
            constraint_applier=add_dataframe_constraints_to_params)
        print(f'Nregions={Nregions}, Nlines={Nlines}')
        model_maker = HyperCube_ModelFunctions.PiecewiseModel(n_regions=Nregions, n_gaussians=Nlines)
        piecewise_model = Model(model_maker.model_function)

        fit_results = []
        self.fit_spaxel(z, params_to_use=params)

        new_df = pd.DataFrame(fit_results)
        if len(new_df) == 0 or 'LineID' not in new_df.columns:
            print("Fit failed for current spaxel.")
            return

        new_df['LineID'] = new_df['LineID'].astype(float)
        svg_colors = [
            'dodgerblue', 'mediumseagreen', 'darkorange', 'mediumpurple',
            'deepskyblue', 'gold', 'steelblue', 'mediumaquamarine',
            'peru', 'cornflowerblue'
        ]
        unique_lines = new_df['LineID'].unique()
        lineid_to_color = {ln: svg_colors[i % len(svg_colors)] for i, ln in enumerate(unique_lines)}
        new_df['color'] = new_df['LineID'].map(lineid_to_color)

        vw = self.viewer_window
        cx, cy = int(vw.current_spaxel[0]), int(vw.current_spaxel[1])

        if isinstance(df_fit, pd.DataFrame) and len(df_fit) > 0 and 'spaxel_x' in df_fit.columns:
            df_fit = df_fit[~((df_fit['spaxel_x'] == cx) & (df_fit['spaxel_y'] == cy))]
            df_fit = pd.concat([df_fit, new_df], ignore_index=True)
        else:
            df_fit = new_df

        viewing_fit = True

        for _line in vw.spectrum_ax.lines[:]:
            if _line.get_label() != '_child0':
                try: _line.remove()
                except ValueError: pass
        vw.gaussian_component_lines.clear()
        df_cont['lineactor'] = None

        for region_ID in np.unique(np.int64(df_cont['region_ID'])):
            vw.rebuild_plot(region_ID, from_file=True, show_init=False, show_fit=True, x=cx, y=cy)
        vw.spectrum_canvas.draw_idle()

        # Persist this spaxel's edited model as its override (df may have been
        # reassigned by constraint expansion, so snapshot the current active model).
        ov_cont = df_cont.copy(deep=True)
        ov_df = df.copy(deep=True)
        if 'lineactor' in ov_cont.columns:
            ov_cont['lineactor'] = None
        if 'curveactor' in ov_df.columns:
            ov_df['curveactor'] = None
        spaxel_overrides[(cx, cy)] = {'df_cont': ov_cont, 'df': ov_df}
        if getattr(vw, '_edited_overlay_on', False):
            vw._draw_edited_overlay()
        if getattr(vw, '_prior_overlay_on', False):
            vw._draw_prior_overlay()

        # Exit edit mode (re-enables structure controls); the override persists.
        if getattr(vw, '_edit_spaxel', None) is not None:
            vw._edit_spaxel = None
            self.rebuild_fit_panel(show_fit=True, x=cx, y=cy)

        vw._init_guess_spaxel = None
        if getattr(vw, '_blue_rect', None) is not None:
            vw._blue_rect.set_visible(False)
            vw.canvas.draw_idle()

        # This spaxel's values changed, so any map on screen (and its colorbar)
        # is now one spaxel out of date.
        self.refresh_displayed_map()

        print(f"Fit complete for spaxel ({cx}, {cy}).")


    def fit_cube(self, refit=False, rchisq_thresh=None, qual_col=None, qual_op='>',
                 bad_spaxels_override=None, criteria=None, seeds_k=3,
                 radius_cap=3, max_passes=5, never_worse=True):
        global df, df_fit, fit_results, snr_mask, piecewise_model, line, new_results#,params
        global base_df_cont, base_df, spaxel_overrides, df_stellar

        # A fresh cube fit (re)defines the locked schema template that all
        # per-spaxel overrides must conform to, and invalidates old overrides.
        if not refit:
            base_df_cont = df_cont.copy(deep=True)
            base_df = df.copy(deep=True)
            if 'lineactor' in base_df_cont.columns:
                base_df_cont['lineactor'] = None
            if 'curveactor' in base_df.columns:
                base_df['curveactor'] = None
            spaxel_overrides = {}

        if self.viewer_window.is_1d_spectrum == False:
            nx, ny = np.shape(FITS_DATA)[2], np.shape(FITS_DATA)[1]
        else:
            nx = 1
            ny = 1
            
        total_spaxels = nx * ny
    
        app = QApplication.instance() or QApplication([])

        # Progress UI — embedded in the Fit Parameters panel (not a popup).
        progress_bar = self.fit_progress_bar
        status_label = self.fit_progress_label
        progress_bar.setRange(0, total_spaxels)
        progress_bar.setValue(0)
        status_label.setText(f"Fitting spaxel 0 / {total_spaxels}")
        self.fit_progress_frame.setVisible(True)
        QApplication.processEvents()
    
        # Constants for velocity calculation
        c = 299792.458  # km/s
        
        # Get galaxy redshift
        if df_obs['redshift'].item() == '':
            z = 0
        else:
            z = df_obs['redshift'].item()
    
        # Model parameters. The builder lives in the Qt-free kernel so the GUI,
        # the single-spaxel path and the headless runner share one
        # implementation; the two constraint translators are injected because
        # they live here, in the Qt module.
        params, Nregions, Nlines, df = HyperCube_fit.build_params(
            df, df_cont, z,
            velocity_updater=update_constraints_with_velocity,
            constraint_applier=add_dataframe_constraints_to_params)
    
        # print("\nParameters with Constraints:")
        # params.pretty_print()
        print(f'Nregions={Nregions}, Nlines={Nlines}')
        model_maker = HyperCube_ModelFunctions.PiecewiseModel(n_regions=Nregions, n_gaussians=Nlines)
        piecewise_model = Model(model_maker.model_function)
        # piecewise_model = Model(HyperCube_ModelFunctions.model_chooser(Nregions, Nlines))
        
        # Save the spaxel the user has locked before the loop mutates current_spaxel
        _locked_spaxel = self.viewer_window.current_spaxel

        if len(fit_results) > 0 and not refit:
            fit_results = []
            
        # Handle refit case: either an explicit set of flagged spaxels
        # (bad_spaxels_override, from the Rectify dialog's arbitrary-map
        # selection) or the legacy single-column threshold.
        _have_quality = ('qa_core_cont_ratio' in df_fit.columns
                         or 'rchisq' in df_fit.columns) if (
                            'df_fit' in globals() and len(df_fit) > 0) else False
        if refit and _have_quality and (bad_spaxels_override is not None
                                        or rchisq_thresh is not None):
            fit_results = []

            # Goodness is a QUALITY judgement, made independently of how spaxels
            # were flagged for repair. This is the crux of the pass: a donor has
            # to be *good*, not merely un-flagged. Previously `good_set` was
            # "everything the user's filter did not catch", so a neighbour with a
            # terrible core/continuum ratio was an eligible seed as long as the
            # flagging criterion happened to miss it.
            if criteria is None:
                criteria = hcq.default_criteria()
            _qmap = hcq.score_map(df_fit, criteria)          # {(x,y): (good, score)}
            spx_score = {xy: sc for xy, (_g, sc) in _qmap.items()}
            quality_good = {xy for xy, (g, _s) in _qmap.items() if g}
            print(f"Rectify: goodness = {hcq.summarise(criteria)}")

            if bad_spaxels_override is not None:
                # Explicit flagged set from the dialog: the spaxels to repair.
                # Donors are still gated on quality, so a flagged-but-good spaxel
                # is repaired yet may also seed others, and an unflagged-but-bad
                # one is left alone yet never seeds anything.
                bad_set = {(int(x), int(y)) for (x, y) in bad_spaxels_override}
                good_set = quality_good - bad_set
                bad_spaxels = pd.DataFrame(sorted(bad_set),
                                           columns=['spaxel_x', 'spaxel_y'])
                print(f"Rectify: {len(bad_spaxels)} flagged / {len(_qmap)} fitted "
                      f"spaxels (custom selection), {len(good_set)} usable as seeds")
            else:
                # Flag on a single column / operator / threshold (kept for
                # callers that pass rchisq_thresh directly rather than a
                # pre-computed flagged set).
                _flag_col = (qual_col if (qual_col is not None and qual_col in df_fit.columns)
                             else 'qa_core_cont_ratio')
                _per = df_fit.drop_duplicates(subset=['spaxel_x', 'spaxel_y'])
                flag = {}
                for _, rr in _per.iterrows():
                    try:
                        sx, sy = int(rr['spaxel_x']), int(rr['spaxel_y'])
                    except (TypeError, ValueError):
                        continue
                    flag[(sx, sy)] = _safe_float(rr.get(_flag_col))

                def _flag_bad(v):
                    if not np.isfinite(v):
                        return True
                    if qual_op == '<-':
                        return v < -rchisq_thresh
                    if qual_op == 'abs>':
                        return abs(v) > rchisq_thresh
                    return v > rchisq_thresh  # default: '>'

                bad_set = {xy for xy, v in flag.items() if _flag_bad(v)}
                good_set = quality_good - bad_set
                bad_spaxels = pd.DataFrame(sorted(bad_set),
                                           columns=['spaxel_x', 'spaxel_y'])
                _op_str = {'<-': f'< -{rchisq_thresh}',
                           'abs>': f'|·|> {rchisq_thresh}'}.get(
                    qual_op, f'> {rchisq_thresh}')
                print(f"Rectify: {len(bad_spaxels)} bad / {len(flag)} fitted spaxels "
                      f"({_flag_col} {_op_str}), {len(good_set)} usable as seeds")

            # Rows committed so far, keyed by spaxel, so a later pass can replace
            # what an earlier pass wrote rather than appending a second copy.
            committed = {}
            # Live view of the cube's quality: repairs land here immediately, so
            # a spaxel fixed in this pass can seed its neighbours in the next one
            # (and, because `pending` is consulted below, later in this one).
            live_good = set(good_set)
            live_score = dict(spx_score)

            def _rows_for(xy):
                """This spaxel's current best rows, as a frame.

                Must consult `committed` first: df_fit is only merged after every
                pass, so a spaxel repaired earlier in this run still carries its
                OLD (bad) values there. Seeding from df_fit alone would hand a
                donor's pre-repair parameters to its neighbour and quietly
                undo the propagation.
                """
                got = committed.get(xy)
                if got:
                    return pd.DataFrame(got)
                return df_fit[(df_fit['spaxel_x'] == xy[0]) &
                              (df_fit['spaxel_y'] == xy[1])]

            self._fit_cancelled = False
            _gate = self.fit_gate()
            todo = [(int(i), int(j)) for i, j in bad_spaxels.itertuples(index=False)
                    if self._gate_allows(_gate, int(i), int(j))]
            n_skipped = len(bad_spaxels) - len(todo)
            total_fits = 0
            _t0 = time.perf_counter()

            for _pass in range(1, max(1, int(max_passes)) + 1):
                if not todo:
                    break
                # Flood-fill order: spaxels with the most good neighbours first,
                # so repairs spread inward from the rim of a bad patch rather
                # than in raster order. Ties broken by current score (best first).
                todo.sort(key=lambda xy: (
                    -len(self._good_donors(xy[0], xy[1], live_good, live_score,
                                           radius_cap=1, k=8)[0]),
                    live_score.get(xy, np.inf)))

                still_bad, n_rescued, n_improved = [], 0, 0
                for n_done, (i, j) in enumerate(todo, start=1):
                    if self._fit_cancelled:
                        # Stop here, but keep what has already been repaired:
                        # every committed spaxel is a finished, better fit, and
                        # discarding them would punish the user for stopping.
                        still_bad.extend(todo[n_done - 1:])
                        break
                    self.viewer_window.current_spaxel = (i, j)

                    # Candidate 0 — the incumbent, scored from the fit this
                    # spaxel already has. Costs nothing (no re-fit) and acts as
                    # the floor: with never_worse, Rectify cannot degrade a
                    # spaxel, which is what makes iterating safe.
                    inc_rows = committed.get((i, j))
                    if inc_rows is None:
                        inc_rows = df_fit[(df_fit['spaxel_x'] == i) &
                                          (df_fit['spaxel_y'] == j)].to_dict('records')
                    # (committed rows are already dicts; df_fit slice converted above)
                    best_score = (hcq.score(inc_rows[0], criteria) if inc_rows else np.inf)
                    best_rows, best_seed = (inc_rows if never_worse else None), 'incumbent'
                    was_score = best_score

                    donors, radius = self._good_donors(i, j, live_good, live_score,
                                                       radius_cap=radius_cap, k=seeds_k)
                    # Every good neighbour is a free, physically-plausible restart.
                    # Try them best-first and stop at the first that lands a good
                    # fit — that early exit is what keeps the common case at the
                    # one fit per spaxel this cost before.
                    tried_any = False
                    for nb in donors:
                        seed = self._params_from_fit_row(params, _rows_for(nb))
                        c_score, c_good, c_rows = self._fit_candidate(z, seed, criteria)
                        total_fits += 1
                        tried_any = True
                        if c_rows and c_score < best_score:
                            best_score, best_rows = c_score, c_rows
                            best_seed = f'neighbour({nb[0]},{nb[1]})@r{radius}'
                        if c_good:
                            break

                    if not tried_any:
                        # No good spaxel within radius_cap — fall back to the
                        # model's own initial guesses, as before.
                        c_score, c_good, c_rows = self._fit_candidate(
                            z, params.copy(), criteria)
                        total_fits += 1
                        if c_rows and c_score < best_score:
                            best_score, best_rows, best_seed = c_score, c_rows, 'base'

                    # Targeted multi-start only once every neighbour seed failed.
                    _best_good = bool(best_rows) and hcq.is_good(best_rows[0], criteria)
                    if not _best_good:
                        _base = (self._params_from_fit_row(params, _rows_for(donors[0]))
                                 if donors else params.copy())
                        for _label, cand in self._targeted_restarts(_base):
                            c_score, c_good, c_rows = self._fit_candidate(z, cand, criteria)
                            total_fits += 1
                            if c_rows and c_score < best_score:
                                best_score, best_rows = c_score, c_rows
                                best_seed = f'restart:{_label}'
                            if c_good:
                                break

                    if best_rows:
                        for _r in best_rows:
                            _r['rectify_pass'] = (0 if best_seed == 'incumbent' else _pass)
                            _r['rectify_seed'] = best_seed
                            _r['rectify_score'] = (float(best_score)
                                                   if np.isfinite(best_score) else np.nan)
                        committed[(i, j)] = best_rows
                        live_score[(i, j)] = best_score
                        if best_seed != 'incumbent' and best_score < was_score:
                            n_improved += 1

                    # Goodness is the AND-gate over the criteria, NOT the mean
                    # score: a spaxel that fails one metric but averages below 1
                    # must never be admitted to `live_good`, or it would seed its
                    # neighbours from a fit the criteria reject.
                    if best_rows and hcq.is_good(best_rows[0], criteria):
                        n_rescued += 1
                        live_good.add((i, j))     # now usable as a donor
                    else:
                        still_bad.append((i, j))

                    progress_bar.setValue(min(int(progress_bar.maximum()),
                                              int(n_done * nx * ny / max(1, len(todo)))))
                    status_label.setText(
                        f"Rectify pass {_pass}: spaxel ({i}, {j})")
                    QApplication.processEvents()

                    if n_done % 500 == 0 and psutil.virtual_memory().percent > 80:
                        gc.collect()

                print(f"Rectify pass {_pass}/{max_passes}: {n_rescued} rescued, "
                      f"{n_improved} improved, {len(still_bad)} still bad")

                # Show this pass's result before starting the next one, so the
                # map fills in live instead of jumping once at the very end.
                # df_fit is only merged after all passes, so splice this pass's
                # rows into a temporary view for the redraw.
                if committed:
                    _saved = df_fit
                    try:
                        _new = pd.DataFrame([r for rows in committed.values()
                                             for r in rows])
                        _keep = _saved.merge(
                            _new[['spaxel_x', 'spaxel_y', 'LineID']],
                            on=['spaxel_x', 'spaxel_y', 'LineID'], how='left',
                            indicator=True).query('_merge == "left_only"').drop(
                            columns='_merge')
                        df_fit = pd.concat([_keep, _new], ignore_index=True)
                        self.refresh_displayed_map()
                        QApplication.processEvents()
                    except Exception as e:
                        print(f'Rectify: interim map refresh skipped ({e})')
                    finally:
                        df_fit = _saved

                todo = still_bad
                # A pass that rescued nothing cannot do better next time: the
                # good set it would draw on is unchanged.
                if n_rescued == 0 or self._fit_cancelled:
                    break

            for _rows in committed.values():
                fit_results.extend(_rows)
            _n_bad0 = len(bad_spaxels) - n_skipped
            print(f"Rectify: {_n_bad0 - len(todo)}/{_n_bad0} spaxels now good "
                  f"({total_fits} fits, {time.perf_counter() - _t0:.1f} s"
                  + (f", {n_skipped} skipped below SNR" if n_skipped else "")
                  + (" — CANCELLED, repairs so far were kept"
                     if self._fit_cancelled else "") + ")")

            # Nothing was re-fit (every flagged spaxel sat below the SNR gate):
            # leave df_fit exactly as it was rather than merging an empty frame.
            if not fit_results:
                print('Rectify: nothing to merge — df_fit unchanged.')
                self.viewer_window.current_spaxel = _locked_spaxel
                self.fit_progress_frame.setVisible(False)
                return

            # Merge results (keeping LineID matching)
            new_results = pd.DataFrame(fit_results)

            # First, drop the rows from df_fit that match the rows in df_new (on the three columns)
            df_fit_filtered = df_fit.merge(
                new_results[['spaxel_x', 'spaxel_y', 'LineID']],
                on=['spaxel_x', 'spaxel_y', 'LineID'],
                how='left',
                indicator=True
            ).query('_merge == "left_only"').drop(columns='_merge')
            
            # Then, append the new rows
            df_fit = pd.concat([df_fit_filtered, new_results], ignore_index=True)
            # new_results = pd.DataFrame(fit_results[-len(bad_spaxels):])
            # composite_keys = (df_fit['spaxel_x'].astype(str) + '_' + 
            #                  df_fit['spaxel_y'].astype(str) + '_' + 
            #                  df_fit['LineID'].astype(str))
            # new_keys = (new_results['spaxel_x'].astype(str) + '_' + 
            #             new_results['spaxel_y'].astype(str) + '_' + 
            #             new_results['LineID'].astype(str))
            
            # df_fit = df_fit[~composite_keys.isin(new_keys)]
            # df_fit = pd.concat([df_fit, new_results], ignore_index=True)
            
        else:
            # Normal fit over all SNR-gated spaxels. Each spaxel is a full-model
            # fit (continuum of any type + lines across N regions). Distributed
            # across worker processes when Cores > 1; otherwise serial. Any stellar
            # region is fit per spaxel in the same pass (kinematics → V/σ maps;
            # baseline subtracted before the line fit).
            self._fit_cancelled = False
            _has_stellar = ('cont_type' in df_cont.columns and
                            bool((df_cont['cont_type'] == 'stellar').any()))
            _gate = self.fit_gate()
            gated = [(i, j) for i in range(nx) for j in range(ny)
                     if self._gate_allows(_gate, i, j)]
            total = max(len(gated), 1)
            progress_bar.setRange(0, total)
            progress_bar.setValue(0)
            n_workers = self._fit_worker_count()

            seed_vel = None
            if (getattr(self, '_velocity_seed_fit', False) and len(gated) > 1
                    and not self.viewer_window.is_1d_spectrum):
                seed_vel = self._velocity_seeds(gated, params, z, status_label)

            try:
                prior_spec = self._cik_prior_spec(z, status_label, params=params, gated=gated)
            except Exception as e:
                QMessageBox.warning(self, 'CiK prior',
                                    f'The CiK prior cannot score this fit, so the cube was not fitted:\n{e}\n\n'
                                    'Untick "CiK prior" to fit without it.')
                return

            if (n_workers > 1 and len(gated) > 1
                    and not self.viewer_window.is_1d_spectrum):
                try:
                    _stellar_rows = self._fit_cube_parallel(
                        gated, params, z, Nregions, Nlines, n_workers,
                        progress_bar, status_label, total, seed_vel=seed_vel,
                        prior_spec=prior_spec)
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f"Parallel fit failed ({type(e).__name__}: {e}); "
                          f"falling back to serial.")
                    fit_results.clear()
                    _stellar_rows = self._fit_cube_serial(
                        gated, params, z, progress_bar, status_label, total,
                        seed_vel=seed_vel, prior_spec=prior_spec)
            else:
                _stellar_rows = self._fit_cube_serial(
                    gated, params, z, progress_bar, status_label, total,
                    seed_vel=seed_vel, prior_spec=prior_spec)

            if _has_stellar:
                df_stellar = pd.DataFrame(_stellar_rows)
            # After fitting, create the results dataframe
            df_fit = pd.DataFrame(fit_results)
        
        # Clean up the dataframe
        if 'fit_success' in df_fit.columns:
            # Handle failed fits
            df_fit['success'] = df_fit.get('success', True) & ~df_fit['fit_success'].isna()
            df_fit.drop(columns=['fit_success'], inplace=True, errors='ignore')
        
        # Assign colors to the lines for plotting:
        df_fit['LineID'] = df_fit['LineID'].astype(float)
        unique_lines = df_fit['LineID'].unique()
        
        svg_colors = [
            'dodgerblue', 'mediumseagreen', 'darkorange', 'mediumpurple',
            'deepskyblue', 'gold', 'steelblue', 'mediumaquamarine',
            'peru', 'cornflowerblue'
        ]
        
        lineid_to_color = {line: svg_colors[i % len(svg_colors)] for i, line in enumerate(unique_lines)}
        df_fit['color'] = df_fit['LineID'].map(lineid_to_color)

        self.fit_progress_frame.setVisible(False)

        # Refresh the fitted model on the CURRENTLY DISPLAYED spaxel
        vw = self.viewer_window
        # Restore the spaxel the user had locked — fit_cube overwrites current_spaxel
        vw.current_spaxel = _locked_spaxel
        cx, cy = int(_locked_spaxel[0]), int(_locked_spaxel[1])

        # ── Wipe every curve from the spectrum (both dashed and solid init-guess) ──
        # Keep only the raw spectrum step-line (_child0 label)
        for _line in vw.spectrum_ax.lines[:]:
            if _line.get_label() != '_child0':
                try: _line.remove()
                except ValueError: pass
        vw.gaussian_component_lines.clear()
        # Also remove the lineactor refs so rebuild_plot plots fresh lines
        df_cont['lineactor'] = None

        # ── Guard: only rebuild if this spaxel was actually fitted ──────────────
        fitted_spaxels = set(
            zip(df_fit['spaxel_x'].astype(int), df_fit['spaxel_y'].astype(int))
        ) if len(df_fit) > 0 else set()

        if (cx, cy) in fitted_spaxels:
            for region_ID in np.unique(np.int64(df_cont['region_ID'])):
                vw.rebuild_plot(region_ID, from_file=True, show_init=False, show_fit=True, x=cx, y=cy)
        vw.spectrum_canvas.draw_idle()
        # Remove the blue init-guess spaxel marker now that the fit is done
        vw._init_guess_spaxel = None
        if getattr(vw, '_blue_rect', None) is not None:
            vw._blue_rect.set_visible(False)
            vw.canvas.draw_idle()

        # Any fit map on screen is now stale — re-render it from the new df_fit.
        self.refresh_displayed_map()
        self._update_fit_actions()
        # A finished fit brings Fit Parameters to the front of the Workbench
        # (without expanding it if the user collapsed it).
        _wb = getattr(vw, 'workbench', None)
        if _wb is not None:
            _wb.show_pinned()
        vw._refresh_workbench_status()

        print("Fitting complete for entire cube.")


    def add_spectral_frame(self, title_text, df_cont, df, ID, addframe):
        """Creates a spectral region frame and appends it vertically to the scroll area.

        Each frame has:
          - a compact title bar (region name + delete button)
          - a QGridLayout with continuum params in a header row, then one row per line
          - a + Line button at the bottom
        The frame expands horizontally to fill the dock width (scroll is vertical only).
        """
        # df_cont and df arrive as parameters; use local aliases so we can
        # assign back to the module-level globals when addframe is True.
        _df_cont = df_cont
        _df = df

        # ── Init placeholder data if addframe requested ─────────────────────
        data_cont_initreg = {
            'Continuum Name': ['Continuum'],
            'x1': [5000], 'x2': [5010],
            'Slope_0': [0], 'Intercept_0': [0.002],
            'Slope_fit': [np.nan], 'Intercept_fit': [np.nan],
            'region_ID': [ID], 'lineactor': [self.current_line]
        }
        data_lines_initreg = {
            'Line_ID': [0, 1], 'Line_Name': ['line 1', 'line 2'],
            'SNR': [np.nan, np.nan],
            'Amp_0': [0.2348, 0.343], 'Centroid_0': [5504, 6533], 'Sigma_0': [0.345, 0.45],
            'Amp_fit': [np.nan, np.nan], 'Centroid_fit': [np.nan, np.nan],
            'Sigma_fit': [np.nan, np.nan], 'region_ID': [ID, ID]
        }
        if addframe:
            # Write back to module-level globals (can't use 'global' because
            # df_cont and df are also parameter names in this function).
            import sys as _sys
            _g = vars(_sys.modules[__name__])
            _g['df_cont'] = pd.concat([_df_cont, pd.DataFrame(data_cont_initreg)], ignore_index=True)
            _g['df']      = pd.concat([_df,      pd.DataFrame(data_lines_initreg)], ignore_index=True)
            _df_cont = _g['df_cont']
            _df      = _g['df']

        # ── Collapsible Accordion Region Card ───────────────────────────────
        frame = QFrame()
        frame.setProperty("cardRole", "region")
        frame.setObjectName(f"frame_{ID}")
        frame._region_id = int(ID)
        frame.setMinimumWidth(ui_px(0))
        frame.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

        frame_layout = QVBoxLayout(frame)
        frame_layout.setSpacing(4)
        frame_layout.setContentsMargins(8, 6, 8, 6)

        is_collapsed = int(ID) in getattr(self, '_collapsed_regions', set())

        # ── Accordion Header Row ────────────────────────────────────────────
        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(6)

        fold_btn = QPushButton("▸" if is_collapsed else "▾")
        fold_btn.setProperty("cellRole", "hud")
        fold_btn.setFixedSize(ui_px(22), ui_px(22))
        fold_btn.setToolTip("Collapse / expand this spectral region card")
        title_row.addWidget(fold_btn)

        title_lbl = QLabel(title_text)
        title_lbl.setStyleSheet(f"color: #f1f5f9; {ui_font_css('normal')} font-weight: bold;")
        title_row.addWidget(title_lbl)

        summary_lbl = QLabel(self._region_summary_text(ID))
        summary_lbl.setStyleSheet(f"color: #8b95a8; {ui_font_css('small')}")
        frame._summary_lbl = summary_lbl
        title_row.addWidget(summary_lbl)
        title_row.addStretch()

        add_line_btn = QPushButton("+ Line")
        add_line_btn.setProperty("cellRole", "hud")
        add_line_btn.setFixedHeight(ui_px(22))
        if self._edit_mode():
            add_line_btn.setEnabled(False)
            add_line_btn.setToolTip("Disabled while editing a single spaxel (schema is locked)")
        else:
            add_line_btn.setToolTip("Add a new Gaussian emission line to this region (or press G on spectrum)")
            add_line_btn.clicked.connect(partial(self.on_addline_widget, data_frame=df, frame_id=ID))
        title_row.addWidget(add_line_btn)
        self.buttons_dict[(ID, '__add_line__')] = add_line_btn

        del_btn = QPushButton("✕")
        del_btn.setProperty("cellRole", "danger")
        del_btn.setFixedSize(ui_px(22), ui_px(22))
        if self._edit_mode():
            del_btn.setEnabled(False)
            del_btn.setToolTip("Disabled while editing a single spaxel (schema is locked)")
        else:
            del_btn.setToolTip("Delete this spectral region")
            del_btn.clicked.connect(partial(self.on_deleteregion_button_click, frame_id=ID))
        title_row.addWidget(del_btn)
        frame_layout.addLayout(title_row)

        # ── Collapsible Body Widget holding the Region Table Grid ───────────
        body_widget = QWidget(frame)
        grid_layout = QGridLayout(body_widget)
        grid_layout.setHorizontalSpacing(5)
        grid_layout.setVerticalSpacing(3)
        grid_layout.setContentsMargins(2, 2, 2, 2)
        frame._grid_layout = grid_layout
        frame._body_widget = body_widget
        frame_layout.addWidget(body_widget)

        def _toggle_fold():
            rid_int = int(ID)
            now_collapsed = body_widget.isVisible()
            body_widget.setVisible(not now_collapsed)
            fold_btn.setText("▸" if now_collapsed else "▾")
            if now_collapsed:
                self._collapsed_regions.add(rid_int)
            else:
                self._collapsed_regions.discard(rid_int)

        fold_btn.clicked.connect(_toggle_fold)
        body_widget.setVisible(not is_collapsed)

        _, _line_cols = self._visible_line_columns()
        self.add_continuum_buttons(ID, grid_layout)
        n_cols = max(len(_line_cols) + 1, grid_layout.columnCount())

        _cont_spans = self._spread_grid_row(grid_layout, 1, n_cols, last_narrow=False)
        if _cont_spans:
            self._spread_grid_row(grid_layout, 0, n_cols, spans=_cont_spans, last_narrow=False)

        self.add_spectral_lines_button_header(grid_layout)
        self.add_spectral_lines(ID, grid_layout, del_col=n_cols - 1)

        for col in range(n_cols):
            # Line Name gets 1.5x the share of a parameter column: names like
            # "[N II]_6583_b" were truncated at an equal share.
            grid_layout.setColumnStretch(col, 0 if col == n_cols - 1 else (3 if col == 0 else 2))
            grid_layout.setColumnMinimumWidth(col, 0)
        # Stretch only shares out SPARE width, and a docked panel has none, so the
        # name column also gets a floor wide enough for "[N II]_6583_b".
        grid_layout.setColumnMinimumWidth(0, ui_px(112))

        # ── Append to vertical scroll layout ────────────────────────────────
        # Insert before the trailing stretch if one exists, otherwise just append
        count = self.scroll_layout.count()
        last = self.scroll_layout.itemAt(count - 1) if count > 0 else None
        if last and last.spacerItem():
            self.scroll_layout.insertWidget(count - 1, frame)
        else:
            self.scroll_layout.addWidget(frame)

    def update_button_value(self, frame_id, button_name, new_value):
        """Update the button text based on row and column"""
        if any(x in button_name for x in ['sourcename','redshift','resolvingpower']):
            self.source_name_button.setText(f"Source: {df_obs.loc[0, 'sourcename']}")
            self.source_redshift_button.setText(f"z: {df_obs.loc[0, 'redshift']}")
            self.resolving_power_button.setText(f"R: {df_obs.loc[0, 'resolvingpower']}")
            if 'resolvingpower' in button_name:
                # Typed by hand: the derived provenance no longer describes it.
                global R_PROVENANCE
                R_PROVENANCE = ''
                self.resolving_power_button.setToolTip(
                    'Resolving power R (entered by hand)')
        else:
        
            if (frame_id, button_name) in self.buttons_dict:
                button = self.buttons_dict[(frame_id, button_name)]
                if button_name.endswith('~Line_Name'):
                    lid = np.int64(button_name.split('~')[0])
                    rmask = (np.int64(df['region_ID']) == np.int64(frame_id)) & (np.int64(df['Line_ID']) == lid)
                    if rmask.any():
                        face, tip = self._format_line_name_face(df.loc[rmask].iloc[0])
                        button.setText(face)
                        button.setToolTip(tip)
                        return
                button.setText(str(new_value))
    
    def on_deleteregion_button_click(self, frame_id):
        global df, df_cont, base_df_cont, base_df, spaxel_overrides
        """Deletes an entire spectral region: removes all its curves from the plot,
        drops it from df and df_cont, and regenerates the UI."""
        print(f"Deleting region {frame_id}")

        # Keep the locked schema consistent: drop this region from the base
        # template and every per-spaxel override too, so it doesn't reappear
        # when the model is reloaded on lock/unlock/move.
        def _drop_region(d):
            if isinstance(d, pd.DataFrame) and 'region_ID' in d.columns and len(d) > 0:
                return d.drop(d.index[np.int64(d['region_ID']) == frame_id]).reset_index(drop=True)
            return d
        base_df_cont = _drop_region(base_df_cont)
        base_df      = _drop_region(base_df)
        for _k, _ov in spaxel_overrides.items():
            _ov['df_cont'] = _drop_region(_ov['df_cont'])
            _ov['df']      = _drop_region(_ov['df'])

        vw = self.viewer_window
        ax = vw.spectrum_ax

        # Remove all dashed component curves belonging to this region
        for line in ax.lines[:]:
            if line.get_linestyle() in ('--', 'dashed'):
                try:
                    line.remove()
                except ValueError:
                    pass
        vw.gaussian_component_lines.clear()

        # Remove the solid total-model lineactor for this region
        line_actor = df_cont.loc[np.int64(df_cont["region_ID"]) == frame_id, 'lineactor'].item()
        if line_actor is not None and line_actor in ax.lines:
            try:
                line_actor.remove()
            except ValueError:
                pass

        # Drop region from dataframes
        df = df.reset_index(drop=True)
        df = df.drop(df.index[np.int64(df["region_ID"]) == frame_id]).reset_index(drop=True)
        df_cont = df_cont.drop(df_cont.index[np.int64(df_cont["region_ID"]) == frame_id]).reset_index(drop=True)

        # Rebuild UI frames
        self.buttons_dict.clear()
        for i in reversed(range(self.scroll_layout.count())):
            widget = self.scroll_layout.itemAt(i).widget()
            if isinstance(widget, QFrame):
                self.scroll_layout.removeWidget(widget)
                widget.deleteLater()
        self.add_spaxel_info_frame('Observation Data', df_cont, df, df_obs)
        for ID in np.unique(df_cont['region_ID']):
            ID = np.int64(ID)
            self.add_spectral_frame('Spectral Region ' + str(ID + 1), df_cont, df, ID, addframe=False)

        vw.spectrum_canvas.draw_idle()
        # Remove the blue init-guess marker — region is gone
        if len(df_cont) == 0:
            vw._init_guess_spaxel = None
            if getattr(vw, '_blue_rect', None) is not None:
                vw._blue_rect.set_visible(False)
                vw.canvas.draw_idle()

    def on_deleteline_button_click(self, frame_id, line_id):
        global df, df_cont, base_df, spaxel_overrides
        """Deletes a spectral line from df and redraws surviving components."""
        print(f"Deleting line {line_id} from frame {frame_id}")

        # Keep the locked schema consistent: drop this line from the base
        # template and every per-spaxel override too, so it doesn't reappear
        # when the model is reloaded on lock/unlock/move.
        def _drop_line(d):
            if isinstance(d, pd.DataFrame) and {'region_ID', 'Line_ID'}.issubset(d.columns) and len(d) > 0:
                return d.drop(d[(d['region_ID'].astype(int) == frame_id) &
                                (d['Line_ID'].astype(int) == line_id)].index).reset_index(drop=True)
            return d
        base_df = _drop_line(base_df)
        for _k, _ov in spaxel_overrides.items():
            _ov['df'] = _drop_line(_ov['df'])

        vw = self.viewer_window
        ax = vw.spectrum_ax

        # Step 1: wipe every dashed line from the spectrum axes.
        # curveactor refs fall out of sync after reindexing so we nuke all
        # dashed lines and let rebuild_plot redraw survivors cleanly.
        for line in ax.lines[:]:
            if line.get_linestyle() in ('--', 'dashed'):
                try:
                    line.remove()
                except ValueError:
                    pass
        vw.gaussian_component_lines.clear()

        # Step 2: remove the solid total-model lineactor for this region
        for actor in df_cont.loc[df_cont["region_ID"] == frame_id, 'lineactor']:
            if actor and actor in ax.lines:
                try:
                    actor.remove()
                except ValueError:
                    pass

        # Step 3: drop the line from df
        df = df.reset_index(drop=True)
        df = df.drop(df[(df["region_ID"].astype(int) == frame_id) &
                        (df["Line_ID"].astype(int) == line_id)].index)
        df = df.reset_index(drop=True)

        # Step 4: rebuild UI frames
        self.buttons_dict.clear()
        for i in reversed(range(self.scroll_layout.count())):
            widget = self.scroll_layout.itemAt(i).widget()
            if isinstance(widget, QFrame):
                self.scroll_layout.removeWidget(widget)
                widget.deleteLater()
        self.add_spaxel_info_frame('Observation Data', df_cont, df, df_obs)
        for ID in np.unique(df_cont['region_ID']):
            ID = np.int64(ID)
            self.add_spectral_frame(f'Spectral Region {ID + 1}', df_cont, df, ID, addframe=False)

        # Step 5: redraw survivors (use the current spaxel so a stellar region's
        # baseline cache resolves; (0,0) would miss and flatten the model to 0).
        _cx, _cy = 0, 0
        if vw.current_spaxel is not None:
            _cx, _cy = int(vw.current_spaxel[0]), int(vw.current_spaxel[1])
        vw.spectrum_canvas.draw_idle()
        vw.rebuild_plot(region_ID=frame_id, from_file=False, show_init=True, show_fit=False, x=_cx, y=_cy)

    def on_addline_widget(self, data_frame, frame_id):
        global df, df_cont
        # Retrieve the line associated with frame_id
        line_obj = df_cont.loc[df_cont["region_ID"] == frame_id, 'lineactor'].item()
    
        if not isinstance(line_obj, plt.Line2D):
            print(f"Error: No valid line object found.")
            return
    
        # Store the line and initialize Gaussian parameters
        self.active_line = line_obj
        region = df_cont.loc[df_cont["region_ID"] == frame_id]
        self.x1, self.x2 = region["x1"].item(), region["x2"].item()
        self.m, self.b = region["Slope_0"].item(), region["Intercept_0"].item()
        # Generate updated Gaussian + continuum baseline (linear or spline)
        x_vals = np.linspace(self.x1, self.x2, 1000)
        y_line = self.viewer_window._region_baseline(region, x_vals)  # baseline (without Gaussians)
        
        
        # Recompute all Gaussians from scratch (prevents runaway summing)
        y_gaussian_total = np.zeros_like(x_vals)
    
        # Sum over all existing Gaussians in df
        for _, row in df.iterrows():
            y_gaussian_total += row["Amp_0"] * np.exp(-((x_vals - row["Centroid_0"]) ** 2) / (2 * row["Sigma_0"] ** 2))
    
        self.gaussian_amplitude = 0.1
        self.gaussian_x0 = np.mean(x_vals)
        self.gaussian_sigma = 1
        # If we're actively adjusting a new Gaussian, include it
        y_gaussian_new = self.gaussian_amplitude * np.exp(-((x_vals - self.gaussian_x0) ** 2) / (2 * self.gaussian_sigma ** 2))
        y_gaussian_total += y_gaussian_new
    
        # Final y-values
        y_new = y_line + y_gaussian_total
    
        # Update the existing line object
        self.active_line.set_data(x_vals, y_new)
    
        # Redraw dynamically
        self.viewer_window.spectrum_ax.figure.canvas.draw_idle()
        
        if len(df) == 0: 
            line_id = 0
        else:
            line_id = np.max(np.int64(df['Line_ID']))+1
        
        df_new = pd.DataFrame({'Line_ID': [line_id],
                'Line_Name': [f'Line '+str(len(df.loc[df["region_ID"]==frame_id]))],
                'SNR':[np.nan],
                'Rest Wavelength': [np.nan],
                'Amp_0': [self.gaussian_amplitude],
                'Amp_0_lowlim': [0],
                'Amp_0_highlim': [np.inf],
                'Centroid_0': [self.gaussian_x0],
                'Centroid_0_lowlim': [-np.inf],
                'Centroid_0_highlim': [np.inf],
                'Sigma_0': [self.gaussian_sigma],
                'Sigma_0_lowlim': [0],
                'Sigma_0_highlim': [np.inf],
                'Amp_fit': [np.nan],
                'Centroid_fit': [np.nan],
                'Sigma_fit': [np.nan],
                'region_ID': [frame_id],
                'curveactor': [self.active_line]})
        df = pd.concat([df,df_new])
            
        self.on_addline_button_click(data_frame=df, frame_id=frame_id)
        
        
        
    def print_active_frames(self):
        print("Active frames in the scroll window:")
        for i in range(self.scroll_layout.count()):
            widget = self.scroll_layout.itemAt(i).widget()
            if isinstance(widget, QFrame):
                print(f"Frame ID: {widget.objectName()}")
            else:
                print("Non-frame widget found in scroll layout.")
        
    
    def on_addline_button_click(self, data_frame, frame_id):
        global df

        # Find the corresponding frame in the UI
        frame = None
        for i in range(self.scroll_layout.count()):
            widget = self.scroll_layout.itemAt(i).widget()
            if isinstance(widget, QFrame) and str(frame_id) in widget.objectName():
                frame = widget
                break
    
        # self.print_active_frames()
    
        if not frame:
            print("Frame not found!")
            return
    
    
        grid_layout = getattr(frame, '_grid_layout', None) or frame.layout().itemAt(1).layout()
        if getattr(frame, '_body_widget', None) is not None and not frame._body_widget.isVisible():
            frame._body_widget.setVisible(True)
            self._collapsed_regions.discard(int(frame_id))

        df_region = df.loc[np.int64(df['region_ID']) == np.int64(frame_id)]
        n_lines = len(df_region)
        last_row_idx = n_lines - 1

        _, button_columns = self._visible_line_columns()
        del_col = max(len(button_columns), grid_layout.columnCount() - 1)
        row_series = df_region.iloc[last_row_idx]
        new_line_id = np.int64(row_series['Line_ID'])
        grid_row = 3 + last_row_idx * 2

        for col, col_name in enumerate(button_columns):
            button_name = f"{new_line_id}~{col_name}"
            button_text = self._line_button_text(row_series, col_name)
            btn = FrameButton(button_text, last_row_idx, col, frame_id, button_name)
            btn.setFixedHeight(ui_px(24))
            self._configure_line_cell_button(btn, row_series, frame_id, col_name)
            grid_layout.addWidget(btn, grid_row, col)
            self.buttons_dict[(frame_id, button_name)] = btn

        del_btn = FrameButton('✕', last_row_idx, del_col, frame_id, f'del_line_{new_line_id}', cell_role='danger')
        del_btn.setFixedSize(ui_px(22), ui_px(22))
        del_btn.setToolTip('Delete this emission line')
        del_btn.clicked.connect(partial(self.on_deleteline_button_click, frame_id=frame_id, line_id=new_line_id))
        grid_layout.addWidget(del_btn, grid_row, del_col)
        self.buttons_dict[(frame_id, f'del_line_{new_line_id}')] = del_btn

        self._refresh_region_summaries()

        # """
    
    def clear_snr_visualizer(self, frame_id, button_name):
        global df
        self.viewer_window.draw_image(FITS_DATA,cmap='gray',scale='linear',from_fits=True)
        self.update_button_value(frame_id, button_name, np.nan)
        df.loc[(df['region_ID'].astype(int)==frame_id) &
                        (df['Line_ID'].astype(float)==float(button_name.split('~')[0])),'SNR'] = np.nan


    def _show_source_dialog(self):
        """Target metadata dialog (Source, z, R) with NED name & coordinate resolution."""
        global df_obs, FITS_HEADER, R_PROVENANCE

        current_name = str(df_obs.loc[0, 'sourcename'])     if len(df_obs) > 0 else ''
        current_z    = str(df_obs.loc[0, 'redshift'])       if len(df_obs) > 0 else ''
        current_rp   = str(df_obs.loc[0, 'resolvingpower']) if len(df_obs) > 0 else ''

        dialog = QDialog(self.viewer_window)
        dialog.setWindowTitle('Target Metadata (Source, z, R)')
        dialog.setMinimumWidth(ui_px(430))
        layout = QVBoxLayout(dialog)
        layout.setSpacing(8)

        # ── Name + z + R form ─────────────────────────────────────────────────
        form = QFormLayout()
        name_edit = QLineEdit(current_name)
        name_edit.setPlaceholderText('e.g. NGC 1068')
        z_edit = QLineEdit('' if current_z == 'nan' else current_z)
        z_edit.setPlaceholderText('e.g. 0.0394')
        rp_edit = QLineEdit('' if current_rp == 'nan' else current_rp)
        rp_edit.setPlaceholderText('e.g. 3000')
        form.addRow('Source name:', name_edit)
        coords_box = SourceCoordsBox(self.viewer_window, dialog)
        form.addRow(coords_box)
        form.addRow('Redshift (z):', z_edit)
        form.addRow('Resolving power (R):', rp_edit)
        layout.addLayout(form)

        # ── Resolve buttons ───────────────────────────────────────────────────
        ned_row = QHBoxLayout()
        resolve_name_btn  = QPushButton('Resolve name (NED)')
        resolve_coord_btn = QPushButton('Resolve coordinates (NED)')
        ned_row.addWidget(resolve_name_btn)
        ned_row.addWidget(resolve_coord_btn)
        layout.addLayout(ned_row)

        # ── Status label ──────────────────────────────────────────────────────
        status = QLabel('')
        status.setWordWrap(True)
        layout.addWidget(status)

        # ── OK / Cancel ───────────────────────────────────────────────────────
        btn_row = QHBoxLayout()
        ok_btn     = QPushButton('OK');     ok_btn.setDefault(True)
        cancel_btn = QPushButton('Cancel')
        btn_row.addWidget(ok_btn)
        btn_row.addWidget(cancel_btn)
        layout.addLayout(btn_row)

        # ── Helpers ───────────────────────────────────────────────────────────
        def _apply_result(ned_name, ned_z):
            """Write the NED redshift into HyperCube state, keeping the user's name.

            NED is consulted for the MEASUREMENT, never to relabel the target.
            """
            user_name = name_edit.text().strip()
            label = user_name or ned_name
            name_edit.setText(label)
            z_edit.setText(f'{ned_z:.6f}')
            df_obs.loc[0, 'sourcename'] = label
            df_obs.loc[0, 'redshift']   = ned_z
            self.source_name_button.setText(f'Source: {label}')
            self.source_redshift_button.setText(f'z: {ned_z}')
            if hasattr(self.viewer_window, 'bkg_image_btn'):
                self.viewer_window.bkg_image_btn.setEnabled(True)

        def _query_ned_by_name():
            name = name_edit.text().strip()
            if not name:
                status.setText('Please enter a source name first.')
                return
            status.setText(f'Querying NED for "{name}"…')
            dialog.repaint()
            try:
                try:
                    from astroquery.ipac.ned import Ned
                    result = Ned.query_object(name)
                    ned_name = str(result['Object Name'][0])
                    ned_z = float(result['Redshift'][0])
                except ImportError:
                    import urllib.request, urllib.parse
                    enc = urllib.parse.quote(name)
                    url = (f'https://ned.ipac.caltech.edu/cgi-bin/nph-objsearch'
                           f'?objname={enc}&extend=no&of=ascii_tab&list_limit=1'
                           f'&img_stamp=false&zv_breaker=30000'
                           f'&out_csys=Equatorial&out_equinox=J2000.0')
                    req = urllib.request.Request(url, headers={'User-Agent': 'HyperCube/1.0'})
                    with urllib.request.urlopen(req, timeout=10) as r:
                        text = r.read().decode('utf-8', errors='replace')
                    lines = [l for l in text.splitlines() if l and not l.startswith('#')]
                    if not lines:
                        raise ValueError('No results returned by NED')
                    header = lines[0].split('\t')
                    row    = lines[1].split('\t')
                    d = dict(zip(header, row))
                    ned_name = d.get('Object Name', name).strip()
                    z_str    = d.get('Redshift', '').strip()
                    ned_z    = float(z_str) if z_str else None

                if ned_z is None:
                    # Keep the user's label here too; only fill it in if blank.
                    _lbl = name_edit.text().strip() or ned_name
                    status.setText(f'NED matched {ned_name} — no redshift there.')
                    name_edit.setText(_lbl)
                    df_obs.loc[0, 'sourcename'] = _lbl
                    self.source_name_button.setText(f'Source: {_lbl}')
                else:
                    _apply_result(ned_name, ned_z)
                    status.setText(f'✓  {ned_name}   z = {ned_z:.6f}')
            except Exception as e:
                status.setText(f'NED query failed: {e}')

        def _query_ned_by_coords():
            def _no_z(ned_name):
                # Keep the user's label; only fill it in if blank.
                _lbl = name_edit.text().strip() or ned_name
                name_edit.setText(_lbl)
                df_obs.loc[0, 'sourcename'] = _lbl
                self.source_name_button.setText(f'Source: {_lbl}')
            resolve_coords_with_ned(coords_box, status, dialog, _apply_result, _no_z)

        def _commit():
            global R_PROVENANCE
            df_obs.loc[0, 'sourcename'] = name_edit.text().strip()
            z_txt = z_edit.text().strip()
            if z_txt:
                try:
                    df_obs.loc[0, 'redshift'] = float(z_txt)
                except ValueError:
                    pass
            rp_txt = rp_edit.text().strip()
            if rp_txt:
                try:
                    new_rp = float(rp_txt)
                    if str(df_obs.loc[0, 'resolvingpower']) != rp_txt:
                        R_PROVENANCE = ''
                    df_obs.loc[0, 'resolvingpower'] = int(new_rp) if new_rp.is_integer() else new_rp
                except ValueError:
                    pass
            self.sync_obs_buttons()
            if name_edit.text().strip() and hasattr(self.viewer_window, 'bkg_image_btn'):
                self.viewer_window.bkg_image_btn.setEnabled(True)
            dialog.accept()

        resolve_name_btn.clicked.connect(_query_ned_by_name)
        resolve_coord_btn.clicked.connect(_query_ned_by_coords)
        ok_btn.clicked.connect(_commit)
        name_edit.returnPressed.connect(_commit)
        z_edit.returnPressed.connect(_commit)
        rp_edit.returnPressed.connect(_commit)
        cancel_btn.clicked.connect(dialog.reject)

        dialog.exec_()

    def on_button_click(self, data_frame, frame_id, button_name):
        """Handle button click, show a QLineEdit for editing the value"""
        global df_cont, df
        print(str(frame_id)+', '+button_name)
        if 'SNR' in button_name:
            # Create a dialog window with two input fields
            snr_window = QDialog(self)
            snr_window.setWindowTitle(f'Line Name and Parameter Constraints')
            
            # Create layout
            layout = QVBoxLayout()
            
            # Input box with placeholder text
            text_box = QLineEdit()
            # print(df)
            # print(f'frame_id = {frame_id}')
            # print(f'button_name = {button_name}')
            snr_value = df.loc[
                (df['region_ID'].astype(np.int64) == frame_id) & 
                (df['Line_ID'].astype(np.float64) == np.float64(button_name.split('~')[0])),
                'SNR'].item()
            # Convert to float safely
            try:
                snr_value = np.float64(snr_value)  # Converts valid numbers and "nan" strings to float
            except ValueError:
                snr_value = np.nan  # If conversion fails, assume NaN
                
            # Check for NaN properly
            if not np.isnan(snr_value):
                text_box.setText(str(snr_value))
            else:
                text_box.setPlaceholderText("Enter SNR threshold")
            
            layout.addWidget(text_box)    
            
            # Button layout (side-by-side buttons)
            button_layout = QHBoxLayout()
            
            # "Accept" button — keep the current SNR threshold and close.
            # Disabled until an SNR map has actually been calculated.
            accept_button = QPushButton("Accept")
            accept_button.setEnabled(False)
            accept_button.clicked.connect(snr_window.close)

            # "Calculate" button — compute and display the SNR map, then allow Accept
            visualize_button = QPushButton("Calculate")
            visualize_button.clicked.connect(lambda: self.on_submit(text_box, data_frame, frame_id, button_name, button_type='SNR'))
            visualize_button.clicked.connect(lambda: accept_button.setEnabled(True))
            button_layout.addWidget(visualize_button)

            button_layout.addWidget(accept_button)

            # "Cancel" button — reset to white-light image and close
            clear_button = QPushButton("Cancel")
            clear_button.clicked.connect(lambda: self.clear_snr_visualizer(frame_id, button_name))
            clear_button.clicked.connect(snr_window.close)
            button_layout.addWidget(clear_button)
            
            # Add button layout to main layout
            layout.addLayout(button_layout)
            
            # Set layout and show the window
            snr_window.setLayout(layout)
            snr_window.show()
            
        if ('_highlim' in button_name) or ('_lowlim' in button_name):
            _param = button_name.split('~')[1]
            _rowmask = ((df['region_ID'].astype(int) == frame_id) &
                        (df['Line_ID'].astype(float) == float(button_name.split('~')[0])))
            _raw = df.loc[_rowmask, _param].item()
            if _param.startswith('Sigma_0'):
                _cen0 = df.loc[_rowmask, 'Centroid_0'].item()
                string = self._format_sigma_bound_kms(_raw, _cen0)
            else:
                string = _fmt_param(_raw, _param)
            self._start_inline_cell_edit(frame_id, button_name, string, df, 'param_limit')

        else:
            if any(x in button_name for x in ['sourcename', 'redshift', 'resolvingpower']):
                if 'sourcename' in button_name:
                    self._show_source_dialog()
                else:
                    string = df_obs[button_name].item()
                    text_box = self._popup_editor(frame_id, button_name, string)
                    text_box.returnPressed.connect(
                        lambda: self.on_submit(text_box, data_frame, frame_id, button_name, button_type='obs_button'))
                return

            prefix = button_name.split('~')[0]
            if prefix == 'continuum':
                cparam = button_name.split('~')[1]
                if self._edit_mode() and cparam in ('x1', 'x2'):
                    return
                cur = df_cont.loc[np.int64(df_cont['region_ID']) == frame_id, cparam]
                current_val = (str(cur.item()) if cparam == 'Continuum Name' else _fmt(cur.item())) if len(cur) else ''
                self._start_inline_cell_edit(frame_id, button_name, current_val, df_cont, 'continuum_param')
                return

            if prefix == 'stellar':
                sparam = button_name.split('~')[1]
                cur = df_cont.loc[np.int64(df_cont['region_ID']) == frame_id, sparam]
                current_val = _fmt(cur.item()) if len(cur) else ''
                self._start_inline_cell_edit(frame_id, button_name, current_val, df_cont, 'stellar_param')
                return

            if any(p in button_name for p in ['Centroid_0', 'Amp_0', 'Sigma_0']):
                param = button_name.split('~')[1]
                line_id = np.int64(button_name.split('~')[0])
                _rowmask = ((np.int64(df['region_ID']) == frame_id) &
                            (np.int64(df['Line_ID']) == line_id))
                current = df.loc[_rowmask, param]
                _is_sigma = param.startswith('Sigma_0')
                _cen0 = df.loc[_rowmask, 'Centroid_0'].item() if len(current) else np.nan
                if _is_sigma and len(current):
                    current_val = _fmt(sigma_wl_to_kms(current.item(), _cen0))
                else:
                    current_val = _fmt(current.item()) if len(current) else ''
                self._start_inline_cell_edit(frame_id, button_name, current_val, df, 'line_param')
                return

            if 'Rest Wavelength' in button_name:
                line_id = np.int64(button_name.split('~')[0])
                _rowmask = ((np.int64(df['region_ID']) == frame_id) &
                            (np.int64(df['Line_ID']) == line_id))
                cur = df.loc[_rowmask, 'Rest Wavelength']
                cur_txt = _fmt_param(cur.item(), 'Rest Wavelength') if len(cur) else ''
                self._start_inline_cell_edit(frame_id, button_name, cur_txt, df, 'RestWavelength')
                return
    
            if 'Line_Name' in button_name:
                
                lineid = np.int64(button_name.split('~')[0])
                linename = df.loc[(df['region_ID'] == frame_id) & (np.float64(df['Line_ID'])==np.int64(button_name.split('~')[0]))]['Line_Name'].item()
                parname = button_name.split("~")[1].split("_")[0]            
    
                # Create a dialog window with two input fields
                dialog = QDialog(self)
                dialog.setWindowTitle(f'Line Name and Parameter Constraints')
    
                # Layout for the dialog
                layout = QVBoxLayout(dialog)
    
                # Create a horizontal layout for the label and checkmark
                label_layout = QHBoxLayout()
    
                # Label for Initial Guess
                label_line_name = QLabel('Line name:', dialog)
                label_layout.addWidget(label_line_name)
    
                # Create the confirmation label (green checkmark) and hide it initially
                confirm_label = QLabel('✔️', dialog)
                confirm_label.setStyleSheet(f"color: limegreen; {ui_font_css('header')}")
                confirm_label.hide()
    
                # Add the checkmark and ensure it's right next to the label
                label_layout.addWidget(confirm_label)
    
                # Ensure no additional stretching pushes them apart - add a stretch to push to the right
                label_layout.addStretch(1)
    
                # Add the horizontal layout to the main vertical layout
                layout.addLayout(label_layout)
    
                # Function to show and hide the checkmark after 2 seconds
                def on_input_confirmed():
                    confirm_label.show()
                    QTimer.singleShot(2000, confirm_label.hide)
    
                # Text box for line name
                text_box = QLineEdit(dialog)
                text_box.setText(linename)  # Set the initial value from the dataframe
                text_box.setPlaceholderText('Enter new line name')
                text_box.returnPressed.connect(lambda: [self.on_submit(text_box, data_frame, frame_id, button_name, button_type='line_name'), on_input_confirmed()]) # Connect return pressed signal
    
                # Add the text box to the main vertical layout
                layout.addWidget(text_box)
    
                # Collect line names for help dialog and auto-suggest
                current_line_names = df.loc[df['region_ID'] == frame_id, 'Line_Name'].tolist()

                # Label for constraints box with "?" help button
                constraints_header = QHBoxLayout()
                label_constraints = QLabel('Parameter constraints:', dialog)
                constraints_header.addWidget(label_constraints)
                constraints_header.addStretch()
                help_btn = QPushButton('?', dialog)
                help_btn.setFixedSize(ui_px(22), ui_px(22))
                help_btn.setToolTip('Constraint syntax help')
                help_btn.clicked.connect(lambda: self._show_constraints_help(dialog, current_line_names))
                constraints_header.addWidget(help_btn)
                layout.addLayout(constraints_header)

                # Auto-suggest button (wired after text boxes are created below)
                autosuggest_btn = QPushButton('Auto-suggest constraints', dialog)
                autosuggest_btn.setToolTip('Suggest constraints based on initial parameter values')
                layout.addWidget(autosuggest_btn)

                # Helper function to create a numbered QTextEdit with dynamic height
                def create_numbered_textbox(dialog, number, placeholder_text, initial_text=''):
                    box_layout = QHBoxLayout()
    
                    # Add the enumerator (e.g., 1., 2., etc.)
                    label_number = QLabel(f'{number}.', dialog)
                    box_layout.addWidget(label_number)
    
                    # Create the QTextEdit box
                    text_box_constraints = QTextEdit(dialog)
                    text_box_constraints.setPlainText(initial_text)  # Set initial text
                    text_box_constraints.setPlaceholderText(placeholder_text)
    
                    # Set dynamic height based on text metrics with padding
                    font_metrics = QFontMetrics(text_box_constraints.font())
                    text_height = font_metrics.height()
                    padding = 12  # Small padding for better appearance
                    text_box_constraints.setFixedHeight(text_height + padding)
    
                    box_layout.addWidget(text_box_constraints)
                    layout.addLayout(box_layout)
                    return text_box_constraints
    
                # Get existing constraints if available
                constraints_for_line = []
                if 'constraints' in df.columns:
                    try:
                        constraints_value = df.loc[(df['region_ID'] == frame_id) & (df['Line_Name'] == linename), 'constraints'].item()
                        if isinstance(constraints_value, str):
                            # Try to safely evaluate the string as a Python literal (list)
                            try:
                                constraints_list = ast.literal_eval(constraints_value)
                                if isinstance(constraints_list, list) and len(constraints_list) == 5:
                                    constraints_for_line = constraints_list
                                    print(f'constraints (from string): {constraints_for_line}')
                            except (ValueError, SyntaxError):
                                print(f"Warning: Could not parse constraints string: {constraints_value}")
                                constraints_for_line = ['', '', '', '', '']
                        elif isinstance(constraints_value, list) and len(constraints_value) == 5:
                            constraints_for_line = constraints_value
                            print(f'constraints (from list): {constraints_for_line}')
                        else:
                            constraints_for_line = ['', '', '', '', '']
                    except (KeyError, ValueError):
                        constraints_for_line = ['', '', '', '', '']
                else:
                    constraints_for_line = ['', '', '', '', '']
    
                # Create the constraints text boxes with enumerators and initial values
                text_box_constraints_01 = create_numbered_textbox(dialog, 1, f'e.g., amp <= amp_[line name]', constraints_for_line[0] if len(constraints_for_line) > 0 else '')
                text_box_constraints_02 = create_numbered_textbox(dialog, 2, '', constraints_for_line[1] if len(constraints_for_line) > 1 else '')
                text_box_constraints_03 = create_numbered_textbox(dialog, 3, '', constraints_for_line[2] if len(constraints_for_line) > 2 else '')
                text_box_constraints_04 = create_numbered_textbox(dialog, 4, '', constraints_for_line[3] if len(constraints_for_line) > 3 else '')
                text_box_constraints_05 = create_numbered_textbox(dialog, 5, '', constraints_for_line[4] if len(constraints_for_line) > 4 else '')
    
                # Wire auto-suggest now that all text boxes exist
                _tbs = [text_box_constraints_01, text_box_constraints_02,
                        text_box_constraints_03, text_box_constraints_04,
                        text_box_constraints_05]
                autosuggest_btn.clicked.connect(
                    lambda: self._apply_autosuggest(linename, frame_id, _tbs, dialog))

                # ── Kinematic group (K1–K5) ────────────────────────────────
                # Assigning a line to a K-group ties its velocity AND velocity
                # dispersion to the other members during fitting. At most one
                # group per line; clicking the active box again clears it.
                kgroup_header = QHBoxLayout()
                kgroup_label = QLabel('Kinematic group:', dialog)
                kgroup_header.addWidget(kgroup_label)
                kgroup_header.addStretch()
                kgroup_help = QPushButton('?', dialog)
                kgroup_help.setFixedSize(ui_px(22), ui_px(22))
                kgroup_help.setToolTip('What are kinematic groups?')
                kgroup_help.clicked.connect(lambda: QMessageBox.information(
                    dialog, 'Kinematic Groups',
                    'Assign lines to the same K-group to tie their velocity AND '
                    'velocity dispersion together during fitting — they share '
                    'one kinematic solution (equal velocity and equal km/s '
                    'dispersion). One member is the reference: its velocity and '
                    'dispersion stay free and the others are tied to it. A group '
                    'anchors on its first line in model order until you press '
                    '"Make this line the reference for its K-group", which moves '
                    'the anchor to the line whose constraints you are editing — '
                    'usually the best-measured line, not the bluest.\n\n'
                    'Select at most one group per line. Click the active box '
                    'again to remove this line from its group.'))
                kgroup_header.addWidget(kgroup_help)
                layout.addLayout(kgroup_header)

                kgroup_row = QHBoxLayout()
                kgroup_checkboxes = {}
                _current_kgroup = self._kgroup_of(linename)
                for _kg in self.KGROUP_LABELS:
                    cb = QCheckBox(_kg, dialog)
                    cb.setChecked(_kg == _current_kgroup)
                    kgroup_checkboxes[_kg] = cb
                    kgroup_row.addWidget(cb)
                kgroup_row.addStretch()
                layout.addLayout(kgroup_row)

                # Status line that surfaces the group's reference (anchor) line
                kgroup_ref_label = QLabel('', dialog)
                kgroup_ref_label.setWordWrap(True)
                kgroup_ref_label.setStyleSheet(f'color: gray; {ui_font_css("small")}')
                layout.addWidget(kgroup_ref_label)

                # Promote this line to its group's anchor. A group otherwise
                # anchors on whichever member happens to come first in model
                # order, which is rarely the line you would choose — the
                # reference is the one whose velocity and dispersion stay free,
                # so it wants to be the best-measured line in the group, not the
                # bluest. Applies the pending group selection first, so it does
                # the obvious thing whether or not Submit has been pressed.
                kgroup_ref_btn = QPushButton(
                    'Make this line the reference for its K-group', dialog,
                    default=False, autoDefault=False)
                layout.addWidget(kgroup_ref_btn)

                def _promote_to_reference():
                    sel = next((lbl for lbl, box in kgroup_checkboxes.items()
                                if box.isChecked()), '')
                    if not sel:
                        return
                    self._save_line_kgroup(linename, sel)
                    self._set_kgroup_reference(linename)
                    _refresh_kgroup_label()

                kgroup_ref_btn.clicked.connect(_promote_to_reference)

                def _refresh_kgroup_label():
                    sel = next((lbl for lbl, box in kgroup_checkboxes.items()
                                if box.isChecked()), '')
                    if not sel:
                        kgroup_ref_label.setText('')
                        kgroup_ref_btn.setEnabled(False)
                        kgroup_ref_btn.setToolTip(
                            'Assign this line to a K-group first.')
                        return
                    # Would-be members of `sel` in model order, treating this
                    # line's pending selection as authoritative.
                    members = []
                    for n in self._unique_line_names():
                        g = sel if n == linename else self._kgroup_of(n)
                        if g == sel:
                            members.append(n)
                    if len(members) < 2:
                        kgroup_ref_label.setText(
                            f'{sel}: add another line to this group to form a tie.')
                        kgroup_ref_btn.setEnabled(False)
                        kgroup_ref_btn.setToolTip(
                            'A group needs a second line before it has a '
                            'reference to hold.')
                        return
                    ref = self._kgroup_reference(sel, members) or members[0]
                    if ref == linename:
                        kgroup_ref_label.setText(
                            f'This line is the {sel} reference — it holds the '
                            f"group's free velocity & dispersion.")
                        kgroup_ref_btn.setEnabled(False)
                        kgroup_ref_btn.setToolTip(
                            'This line already anchors its group.')
                    else:
                        kgroup_ref_label.setText(
                            f'Tied to {sel} reference: {ref}.')
                        kgroup_ref_btn.setEnabled(True)
                        kgroup_ref_btn.setToolTip(
                            f'Move the {sel} anchor from {ref} to {linename}: '
                            f"{linename}'s velocity and dispersion become the "
                            f'free ones, and the rest of the group ties to them.')

                # Enforce mutual exclusivity (radio-like, but each is clearable)
                def _make_kgroup_handler(active_label):
                    def _handler(state):
                        if state:  # checking this one unchecks the others
                            for lbl, box in kgroup_checkboxes.items():
                                if lbl != active_label and box.isChecked():
                                    box.blockSignals(True)
                                    box.setChecked(False)
                                    box.blockSignals(False)
                        _refresh_kgroup_label()
                    return _handler
                for _kg, cb in kgroup_checkboxes.items():
                    cb.stateChanged.connect(_make_kgroup_handler(_kg))
                _refresh_kgroup_label()

                # Submit button to send constraints, with inline "saved" feedback
                submit_row = QHBoxLayout()
                submit_button = QPushButton('Submit Constraints', dialog, default=False, autoDefault=False)
                submit_confirm = QLabel('✔️ Constraints saved', dialog)
                submit_confirm.setStyleSheet("color: limegreen; font-weight: bold;")
                submit_confirm.hide()

                def _on_submit_constraints():
                    self.submit_constraints(_tbs, frame_id, lineid)
                    selected_group = next(
                        (lbl for lbl, box in kgroup_checkboxes.items() if box.isChecked()), '')
                    self._save_line_kgroup(linename, selected_group)
                    self._refresh_line_name_badges()
                    submit_confirm.show()
                    QTimer.singleShot(2500, submit_confirm.hide)

                submit_button.clicked.connect(_on_submit_constraints)
                submit_row.addWidget(submit_button)
                submit_row.addWidget(submit_confirm)
                submit_row.addStretch()
                layout.addLayout(submit_row)
    
    
                # Increase the width by 10%
                current_width = dialog.width()
                current_height = dialog.height()
                new_width = int(current_width * 2)  # 10% wider
                dialog.resize(350, 100)
    
                # (returnPressed is connected once, where text_box is created —
                # an identical second connect used to live here, so Return ran
                # the submit twice: the second pass tried to remove a matplotlib
                # actor the first had already removed.)

                # Return in the name field must submit the name and nothing
                # else. Qt makes every QPushButton in a dialog an autoDefault
                # button, so Return also fired the first one in tab order — the
                # constraint-syntax '?' — and its help window opened on top of
                # the submit. Clearing the flag on the whole dialog covers the
                # buttons added later too, rather than relying on each one to
                # remember; nothing here wants to be the default button.
                for _btn in dialog.findChildren(QPushButton):
                    _btn.setAutoDefault(False)
                    _btn.setDefault(False)

                # Show the dialog
                dialog.exec_()

    def submit_constraints(self, text_box_constraints_list, frame_id, lineid):
        global df  # Assuming 'df' is a global DataFrame
        """Handles the submission of the constraints from all text boxes and adds them to the DataFrame."""
        all_constraints_text = [text_box.toPlainText() for text_box in text_box_constraints_list]
        # Ensure all_constraints_text has exactly 5 elements
        while len(all_constraints_text) < 5:
            all_constraints_text.append('')
        all_constraints_text = all_constraints_text[:5]
    
        # Find the row to update
        df = df.reset_index(drop=True)
        linename = df.loc[ (df['region_ID'] == frame_id) & (df['Line_ID'] == lineid)]['Line_Name']
        mask = (df['region_ID'] == frame_id) & (df['Line_ID'] == lineid)
    
        if 'constraints' not in df.columns:
            df['constraints'] = [[] for _ in range(len(df))]  # Initialize with empty lists
        for index, row in df.iterrows():
            if mask[index]:
                df.at[index, 'constraints'] = all_constraints_text
            elif not df.at[index, 'constraints'] or not isinstance(df.at[index, 'constraints'], list) or len(df.at[index, 'constraints']) != 5:
                # Only initialize with blank strings if the 'constraints' column
                # doesn't exist or is not a valid 5-element list
                df.at[index, 'constraints'] = ['', '', '', '', '']
    
        print(f"Constraints submitted for region_ID: {frame_id}, Line_Name: {linename}")
        print("Constraints:", all_constraints_text)

    def _show_constraints_help(self, parent, line_names):
        lines_str = ', '.join(line_names) if line_names else '(none defined)'
        text = (
            "<b>Constraint Syntax Reference</b><br><br>"
            "<b>Parameters:</b><br>"
            "&nbsp;&nbsp;<tt>amp</tt> — amplitude (peak height)<br>"
            "&nbsp;&nbsp;<tt>flux</tt> — integrated line flux (amp·&sigma;·&radic;2&pi;)<br>"
            "&nbsp;&nbsp;<tt>sigma</tt> — line width (&sigma;)<br>"
            "&nbsp;&nbsp;<tt>cen</tt> — centroid (wavelength)<br>"
            "&nbsp;&nbsp;<tt>vel</tt> — velocity (converted to centroid internally)<br><br>"
            "<b>Operators:</b>&nbsp;&nbsp;"
            "<tt>&lt;=&nbsp;&nbsp;&lt;&nbsp;&nbsp;&gt;=&nbsp;&nbsp;&gt;&nbsp;&nbsp;==</tt><br><br>"
            "<b>Format:</b><br>"
            "&nbsp;&nbsp;<tt>param op param_[line_name]</tt><br>"
            "&nbsp;&nbsp;<tt>param op 0.5 * param_[line_name]</tt><br><br>"
            "<b>Examples:</b><br>"
            "&nbsp;&nbsp;<tt>amp &lt;= amp_[Halpha]</tt><br>"
            "&nbsp;&nbsp;<tt>sigma &gt;= sigma_[Halpha_b]</tt><br>"
            "&nbsp;&nbsp;<tt>vel == vel_[nii_1]</tt><br>"
            "&nbsp;&nbsp;<tt>amp &lt;= 0.33 * amp_[Halpha]</tt><br>"
            "&nbsp;&nbsp;<tt>flux == 2.94 * flux_[[N II]_6548]</tt> — fixed flux ratio<br>"
            "&nbsp;&nbsp;<tt>flux == 0.44..1.45 * flux_[[S II]_6731]</tt> — flux ratio within a range<br><br>"
            "<b>Velocity ties & windows</b> (Δv in km/s, relative to the "
            "reference line):<br>"
            "&nbsp;&nbsp;<tt>vel == vel_[nii_1]</tt> — same velocity (Δv = 0)<br>"
            "&nbsp;&nbsp;<tt>vel == vel_[nii_1] +- 300</tt> — within ±300 km/s<br>"
            "&nbsp;&nbsp;<tt>vel &lt;= vel_[nii_1] + 300</tt> — at most 300 km/s redward<br>"
            "&nbsp;&nbsp;<tt>vel &gt;= vel_[nii_1] - 300</tt> — at least 300 km/s blueward<br>"
            "<i>(a two-sided minimum |Δv| ≥ X is not supported — pick a side.)</i><br><br>"
            "<b>Tip:</b> to tie velocities across several lines at once, use the "
            "<b>Kinematic group</b> (K1–K5) checkboxes below.<br><br>"
            f"<b>Lines in this region:</b><br>&nbsp;&nbsp;<tt>{lines_str}</tt>"
        )
        dlg = QDialog(parent)
        dlg.setWindowTitle('Constraint Syntax Help')
        dlg.setMinimumWidth(ui_px(380))
        lay = QVBoxLayout(dlg)
        lbl = QLabel(text, dlg)
        lbl.setWordWrap(True)
        lbl.setTextFormat(Qt.RichText)
        lay.addWidget(lbl)
        ok = QPushButton('OK', dlg)
        ok.setDefault(True)
        ok.clicked.connect(dlg.accept)
        lay.addWidget(ok, alignment=Qt.AlignRight)
        dlg.exec_()

    def _suggest_constraints(self, line_name, frame_id):
        """
        Infer constraints by comparing Sigma_0 against partner lines sharing
        the same base name (strip trailing _[a-z] suffix) in the same region.
        Returns list of dicts: {'text', 'amp_direction_choice', 'base'}.
        """
        import re
        base = re.sub(r'_[a-z]$', '', line_name)
        region_df = df[df['region_ID'] == frame_id]
        partners = region_df[
            (region_df['Line_Name'] != line_name) &
            region_df['Line_Name'].str.lower().str.startswith(base.lower())
        ]
        if partners.empty:
            return []

        cur_sigma = float(region_df.loc[region_df['Line_Name'] == line_name, 'Sigma_0'].iloc[0])
        partner = partners.iloc[
            (partners['Sigma_0'].astype(float) - cur_sigma).abs().values.argmax()
        ]
        partner_name = partner['Line_Name']
        partner_sigma = float(partner['Sigma_0'])

        suggestions = []
        rel_diff = abs(cur_sigma - partner_sigma) / max(cur_sigma, partner_sigma, 1e-10)
        if rel_diff > 0.05:
            op = '>=' if cur_sigma > partner_sigma else '<='
            suggestions.append({'text': f'sigma {op} sigma_[{partner_name}]',
                                 'amp_direction_choice': False, 'base': partner_name})
        suggestions.append({'text': f'amp ?? amp_[{partner_name}]',
                            'amp_direction_choice': True, 'base': partner_name})
        return suggestions[:5]

    def _ask_amp_direction(self, parent, line_name, base_name):
        """Prompt user to choose amplitude constraint direction. Returns '<=', '>=' or 'skip'."""
        dlg = QDialog(parent)
        dlg.setWindowTitle('Amplitude direction')
        lay = QVBoxLayout(dlg)
        lbl = QLabel(f'Constrain <b>{line_name}</b> amplitude relative to <b>{base_name}</b>?', dlg)
        lbl.setTextFormat(Qt.RichText)
        lbl.setWordWrap(True)
        lay.addWidget(lbl)
        result = ['<=']
        btn_fainter  = QPushButton(f'amp <= amp_[{base_name}]   (this component is fainter)', dlg)
        btn_brighter = QPushButton(f'amp >= amp_[{base_name}]   (this component is brighter)', dlg)
        btn_skip     = QPushButton('Skip amplitude constraint', dlg)
        btn_fainter.clicked.connect( lambda: [result.__setitem__(0, '<='),   dlg.accept()])
        btn_brighter.clicked.connect(lambda: [result.__setitem__(0, '>='),   dlg.accept()])
        btn_skip.clicked.connect(    lambda: [result.__setitem__(0, 'skip'), dlg.accept()])
        for b in (btn_fainter, btn_brighter, btn_skip):
            lay.addWidget(b)
        dlg.exec_()
        return result[0]

    def _apply_autosuggest(self, line_name, frame_id, text_boxes, parent):
        raw = self._suggest_constraints(line_name, frame_id)
        if not raw:
            QMessageBox.information(
                parent, 'Auto-suggest',
                'No suggestions available — no other components share this '
                "line's base name in this region.")
            return
        suggestions = []
        for item in raw:
            if item['amp_direction_choice']:
                direction = self._ask_amp_direction(parent, line_name, item['base'])
                if direction == 'skip':
                    continue
                suggestions.append(item['text'].replace('??', direction))
            else:
                suggestions.append(item['text'])
        if not suggestions:
            return
        msg = 'Suggested constraints:\n\n'
        msg += '\n'.join(f'  {i+1}. {s}' for i, s in enumerate(suggestions))
        msg += '\n\nApply to constraint boxes? (replaces current content)'
        reply = QMessageBox.question(parent, 'Auto-suggest Constraints', msg,
                                     QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            for i, tb in enumerate(text_boxes):
                tb.setPlainText(suggestions[i] if i < len(suggestions) else '')

    # ── Kinematic groups (velocity ties) ────────────────────────────────────
    def _normalize_constraint_list(self, val):
        """Coerce a stored constraints value into a 5-element list of strings."""
        if isinstance(val, str):
            try:
                parsed = ast.literal_eval(val)
                val = parsed if isinstance(parsed, list) else []
            except (ValueError, SyntaxError):
                val = []
        if not isinstance(val, list):
            val = []
        val = [str(c) for c in val]
        while len(val) < 5:
            val.append('')
        return val[:5]

    def _unique_line_names(self):
        """Ordered unique emission-line names in the model."""
        if 'Line_Name' not in df.columns:
            return []
        seen = []
        for n in df['Line_Name'].tolist():
            n = str(n)
            if n and n != 'nan' and n not in seen:
                seen.append(n)
        return seen

    def _get_velocity_tie(self, line_name):
        """Return the reference line this line's velocity is tied to, or None."""
        if 'constraints' not in df.columns:
            return None
        for val in df.loc[df['Line_Name'] == line_name, 'constraints']:
            for c in self._normalize_constraint_list(val):
                m = re.search(r'vel\s*==\s*vel_\[(.+?)\]', c)
                if m:
                    return m.group(1)
        return None

    # Signature identifying a K-group-managed dispersion tie: equality WITH a
    # numeric factor (e.g. 'sigma == 1.002255 * sigma_[ref]'). This lets us
    # strip K-group ties without touching a user's 'sigma <=/>= sigma_[X]'.
    # A single decimal factor, deliberately NOT a range: `[\d.]+` also matches
    # '1.5..4', which would make a K-group sync strip Smart Constraints' own
    # bounded-ratio constraint (they are different relations and must not
    # cannibalise each other).
    _KG_SIGMA_RE = re.compile(r'sigma\s*==\s*\d+(?:\.\d+)?\s*\*\s*sigma_\[')
    # K-group-managed velocity tie is the *exact* form 'vel == vel_[ref]'
    # (anchored, no trailing window). This must NOT match a user's manual
    # velocity window/one-sided form ('vel == vel_[B] +- 300', 'vel <= ...').
    _KG_VEL_RE = re.compile(r'^\s*vel\s*==\s*vel_\[.*\]\s*$')

    # Signatures identifying constraints authored by Smart Constraints, so
    # re-running it (e.g. switching scenario) replaces its own prior output
    # instead of stacking duplicates, while leaving a user's own manually
    # typed constraints untouched. A manual constraint that happens to match
    # one of these forms is treated as smart-managed too — same accepted
    # trade-off as the K-group tie signatures above.
    _SMART_FLUX_RE = re.compile(r'^\s*flux\s*==\s*[\d.]+(?:\.\.[\d.]+)?\s*\*\s*flux_\[')
    # Each matches BOTH the current bounded-ratio form ('sigma == 1.5..4 *
    # sigma_[core]') and the one-sided form Smart Constraints used to write
    # ('sigma >= sigma_[core]'), so re-running still replaces the output of an
    # older version rather than stacking a second relation on top of it.
    _RATIO_NUM = r'(?:[\d.]+|inf)'
    _SMART_SIGMA_REL_RE = re.compile(
        rf'^\s*sigma\s*(?:>=\s*sigma_\[|==\s*{_RATIO_NUM}\s*\.\.\s*{_RATIO_NUM}\s*\*\s*sigma_\[)')
    _SMART_AMP_REL_RE = re.compile(
        rf'^\s*amp\s*(?:<=\s*amp_\[|==\s*{_RATIO_NUM}\s*\.\.\s*{_RATIO_NUM}\s*\*\s*amp_\[)')
    # Velocity offset constraint on a broad component: a signed Δv interval
    # ('-1500..0') when the side is pinned, a symmetric window ('+- 1500') when
    # only the distance is. The trailing window is what distinguishes both from
    # a K-group velocity tie, so _KG_VEL_RE (anchored on a closing bracket)
    # cannot match either and the two rewrite paths stay independent.
    _SMART_VEL_SIDE_RE = re.compile(
        r'^\s*vel\s*==\s*vel_\[.*\]\s*(?:[-+\d.]+\s*\.\.\s*[-+\d.]+|[-+]-\s*[\d.]+|±\s*[\d.]+)\s*$')

    def _rewrite_smart_constraints(self, line_name, add=None):
        """Rewrite a line's constraints, replacing only Smart-Constraints-
        managed entries (flux ratio / relational sigma / relational amp).
        Mirrors `_rewrite_kgroup_ties`.

        Uses positional indexing (df can carry duplicate index labels, built
        via pd.concat without ignore_index — see save_gaussian's comment —
        so `.at[label, ...]` degrades to `.loc` and raises a length-mismatch
        the moment two lines share a label)."""
        global df
        if 'constraints' not in df.columns:
            df['constraints'] = [['', '', '', '', ''] for _ in range(len(df))]
        col = df.columns.get_loc('constraints')
        for pos in np.where((df['Line_Name'] == line_name).to_numpy())[0]:
            clist = self._normalize_constraint_list(df.iloc[pos, col])
            kept = [c for c in clist if c.strip()
                    and not self._SMART_FLUX_RE.match(c)
                    and not self._SMART_SIGMA_REL_RE.match(c)
                    and not self._SMART_AMP_REL_RE.match(c)
                    and not self._SMART_VEL_SIDE_RE.match(c)]
            if add:
                kept = kept + list(add)
            kept = kept[-5:]
            while len(kept) < 5:
                kept.append('')
            df.iat[pos, col] = kept

    def _rest_wl(self, line_name):
        """Rest wavelength (Å) for a line, or None if missing/invalid."""
        try:
            v = float(df.loc[df['Line_Name'] == line_name, 'Rest Wavelength'].iloc[0])
            return v if (np.isfinite(v) and v > 0) else None
        except (IndexError, KeyError, ValueError, TypeError):
            return None

    def _rewrite_kgroup_ties(self, line_name, add=None):
        """Rewrite a line's constraints, replacing only K-group-managed ties.

        Drops any velocity tie and the K-group sigma-tie signature, then (if
        `add`) appends the new ties LAST so they take precedence over any manual
        sigma constraint in add_dataframe_constraints_to_params (non-destructive:
        the manual constraint stays in the list and re-activates once the ties
        are removed).

        Uses positional indexing (df can carry duplicate index labels, built
        via pd.concat without ignore_index — see save_gaussian's comment —
        so `.at[label, ...]` degrades to `.loc` and raises a length-mismatch
        the moment two lines share a label).
        """
        global df
        if 'constraints' not in df.columns:
            df['constraints'] = [['', '', '', '', ''] for _ in range(len(df))]
        col = df.columns.get_loc('constraints')
        for pos in np.where((df['Line_Name'] == line_name).to_numpy())[0]:
            clist = self._normalize_constraint_list(df.iloc[pos, col])
            kept = [c for c in clist if c.strip()
                    and not self._KG_VEL_RE.match(c)
                    and not self._KG_SIGMA_RE.search(c)]
            if add:
                kept = kept + list(add)      # ties last → override manual sigma
            kept = kept[-5:]                  # keep ties + most-recent manual (5 slots)
            while len(kept) < 5:
                kept.append('')
            df.iat[pos, col] = kept

    def _set_kgroup_ties(self, line_name, reference):
        """Tie this line's velocity AND velocity dispersion to the reference.

        Dispersion is tied in km/s via the rest-wavelength ratio so members
        share one velocity dispersion: sigma = (rest_self/rest_ref) * sigma_ref.
        """
        r_self, r_ref = self._rest_wl(line_name), self._rest_wl(reference)
        ratio = (r_self / r_ref) if (r_self and r_ref) else 1.0
        ties = [f'vel == vel_[{reference}]',
                f'sigma == {ratio:.6f} * sigma_[{reference}]']
        self._rewrite_kgroup_ties(line_name, add=ties)

    def _clear_kgroup_ties(self, line_name):
        self._rewrite_kgroup_ties(line_name, add=None)

    # ── K-group membership (per-line, set from the Line Name dialog) ─────────
    KGROUP_LABELS = ['K1', 'K2', 'K3', 'K4', 'K5']

    def _kgroup_of(self, line_name):
        """Return the K-group label ('K1'..'K5') assigned to a line, or ''."""
        if 'kgroup' not in df.columns:
            return ''
        vals = df.loc[df['Line_Name'] == line_name, 'kgroup']
        for v in vals:
            v = str(v)
            if v in self.KGROUP_LABELS:
                return v
        return ''

    @staticmethod
    def _truthy_flag(v):
        """Is a stored flag set? Tolerates the spellings a round-trip produces."""
        return str(v).strip().lower() not in ('', 'nan', 'none', 'false', '0')

    def _is_kgroup_reference(self, line_name):
        """True if this line was explicitly promoted to its group's anchor."""
        if 'kgroup_ref' not in df.columns:
            return False
        return any(self._truthy_flag(v)
                   for v in df.loc[df['Line_Name'] == line_name, 'kgroup_ref'])

    def _kgroup_reference(self, group_label, members=None):
        """The reference (anchor) line of a K-group.

        The member the user promoted, if one still belongs to the group;
        otherwise the first in model order, which is what a group anchors on
        until somebody chooses. Returns None for a group with fewer than two
        members (no tie yet). `members` overrides the saved membership, so a
        dialog can ask what a group *would* anchor on given a pending change.
        """
        if members is None:
            members = [n for n in self._unique_line_names()
                       if self._kgroup_of(n) == group_label]
        if len(members) < 2:
            return None
        promoted = [n for n in members if self._is_kgroup_reference(n)]
        return promoted[0] if promoted else members[0]

    def _set_kgroup_reference(self, line_name):
        """Promote `line_name` to the anchor of its own K-group.

        Every other member is tied to whichever line holds this flag, so exactly
        one may carry it: setting it here clears it across the rest of the group
        and rebuilds the ties so they point at the new anchor.
        """
        global df
        group = self._kgroup_of(line_name)
        if not group:
            return False
        if 'kgroup_ref' not in df.columns:
            df['kgroup_ref'] = [False] * len(df)
        for n in self._unique_line_names():
            if self._kgroup_of(n) == group:
                df.loc[df['Line_Name'] == n, 'kgroup_ref'] = (n == line_name)
        self._sync_kgroup_constraints()
        return True

    def _save_line_kgroup(self, line_name, group):
        """Persist a line's K-group ('' clears it) and refresh kinematic ties."""
        global df
        if 'kgroup' not in df.columns:
            df['kgroup'] = ['' for _ in range(len(df))]
        previous = self._kgroup_of(line_name)
        df.loc[df['Line_Name'] == line_name, 'kgroup'] = group
        if group != previous and 'kgroup_ref' in df.columns:
            # A promotion belongs to the group it was made in; moving the line
            # (or dropping it out) cannot carry the anchor role along with it.
            df.loc[df['Line_Name'] == line_name, 'kgroup_ref'] = False
        if not group:
            # A line just removed from its group is no longer rebuilt by the
            # sync below (which only touches grouped lines), so clear its ties now.
            self._clear_kgroup_ties(line_name)
        self._sync_kgroup_constraints()

    def _sync_kgroup_constraints(self):
        """Materialize velocity + dispersion ties from K-group membership.

        Within each group one line is the reference anchor — the promoted
        member, else the first in model order — and every other member gets
        ``vel == vel_[reference]`` and a matching velocity-dispersion tie. Lines
        with no K-group are left untouched so manual constraints are preserved.
        """
        if 'kgroup' not in df.columns:
            return
        grouped = [n for n in self._unique_line_names() if self._kgroup_of(n)]
        groups = {}
        for n in grouped:
            groups.setdefault(self._kgroup_of(n), []).append(n)
        # Clear ties on all currently grouped lines, then rebuild.
        for n in grouped:
            self._clear_kgroup_ties(n)
        for label, members in groups.items():
            if len(members) < 2:
                continue
            ref = self._kgroup_reference(label, members) or members[0]
            for m in members:
                if m != ref:
                    self._set_kgroup_ties(m, ref)

    def _line_overlay_color(self, line_id):
        """SVG color used for this line's component curve in the spectrum view.

        Mirrors the lineid_to_color mapping built at fit time so the Line Name
        button border matches the dashed component overlay.
        """
        svg_colors = [
            'dodgerblue', 'mediumseagreen', 'darkorange', 'mediumpurple',
            'deepskyblue', 'gold', 'steelblue', 'mediumaquamarine',
            'peru', 'cornflowerblue'
        ]
        try:
            unique_lines = list(pd.unique(df['Line_ID'].astype(float)))
            idx = unique_lines.index(float(line_id))
        except (ValueError, KeyError, TypeError):
            return None
        return svg_colors[idx % len(svg_colors)]

    def _editable_row_sequence(self, frame_id, button_name):
        """Ordered list of inline-editable button_names in the same row for Tab / Shift+Tab navigation."""
        prefix = button_name.split('~')[0]
        if prefix in ('continuum', 'stellar'):
            candidates = [
                'continuum~Continuum Name', 'continuum~x1', 'continuum~x2',
                'continuum~Slope_0', 'continuum~Intercept_0',
                'stellar~stellar_V_0', 'stellar~stellar_sigma_0',
                'stellar~stellar_scale_0', 'stellar~stellar_h3_0', 'stellar~stellar_h4_0',
            ]
            if self._edit_mode():
                candidates = [c for c in candidates if c not in ('continuum~x1', 'continuum~x2')]
            return [c for c in candidates if (frame_id, c) in self.buttons_dict and self.buttons_dict[(frame_id, c)].isEnabled()]
        lid = prefix
        _, vis_cols = self._visible_line_columns()
        edit_cols = [c for c in vis_cols if c != 'Line_Name' and 'fit' not in c]
        return [f"{lid}~{c}" for c in edit_cols if (frame_id, f"{lid}~{c}") in self.buttons_dict]

    def _start_inline_cell_edit(self, frame_id, button_name, initial_text, data_frame, button_type):
        """Open a zero-popup inline spreadsheet QLineEdit directly inside the clicked cell.

        Enter / click-away commits; Tab / Shift+Tab commits and advances to the
        adjacent editable cell; Escape cancels cleanly.
        """
        btn = self._resolve_target_button(frame_id, button_name)
        if btn is None or not btn.isVisible():
            tb = self._popup_editor(frame_id, button_name, initial_text)
            tb.returnPressed.connect(
                lambda: self.on_submit(tb, data_frame, frame_id, button_name, button_type=button_type))
            return

        if getattr(self, '_active_inline_editor', None) is not None:
            try:
                self._active_inline_editor.close()
            except Exception:
                pass
            self._active_inline_editor = None

        parent = btn.parentWidget() or self.main_widget
        editor = QLineEdit(parent)
        editor.setGeometry(btn.geometry())
        editor.setStyleSheet(
            'QLineEdit { background-color: #0d1017; color: #ffffff; border: 1.5px solid #f59e0b;'
            ' border-radius: 4px; padding: 1px 5px;'
            ' font-family: "Menlo", "Monaco"; }')
        editor.setText('' if initial_text is None else str(initial_text))
        editor.selectAll()

        state = {'done': False}

        def _commit(step=0):
            if state['done']:
                return
            state['done'] = True
            txt = editor.text().strip()
            editor.hide()
            editor.deleteLater()
            self._active_inline_editor = None
            if txt != ('' if initial_text is None else str(initial_text)):
                try:
                    self.on_submit(editor, data_frame, frame_id, button_name, button_type=button_type)
                    if self._edit_mode():
                        self.viewer_window._persist_edit_override()
                    self._refresh_region_summaries()
                    if button_type in ('line_param', 'param_limit'):
                        lid_i = np.int64(button_name.split('~')[0])
                        base_p = button_name.split('~')[1].replace('_lowlim', '').replace('_highlim', '')
                        rmask = (np.int64(df['region_ID']) == frame_id) & (np.int64(df['Line_ID']) == lid_i)
                        mbtn = self.buttons_dict.get((frame_id, f'{lid_i}~{base_p}'))
                        if mbtn is not None and rmask.any():
                            self._style_line_param_button(mbtn, df.loc[rmask].iloc[0], base_p)
                except Exception as exc:
                    print(f'Inline edit ignored ({exc})')
            if step != 0:
                seq = self._editable_row_sequence(frame_id, button_name)
                if button_name in seq:
                    nxt = seq[(seq.index(button_name) + step) % len(seq)]
                    QTimer.singleShot(0, lambda: self.on_button_click(data_frame, frame_id, nxt))

        def _cancel():
            if state['done']:
                return
            state['done'] = True
            editor.hide()
            editor.deleteLater()
            self._active_inline_editor = None

        class _CellFilter(QObject):
            def eventFilter(self_f, obj, ev):
                if ev.type() == QEvent.KeyPress:
                    if ev.key() == Qt.Key_Escape:
                        _cancel()
                        return True
                    if ev.key() in (Qt.Key_Return, Qt.Key_Enter):
                        _commit(0)
                        return True
                    if ev.key() == Qt.Key_Tab:
                        _commit(+1)
                        return True
                    if ev.key() == Qt.Key_Backtab:
                        _commit(-1)
                        return True
                elif ev.type() == QEvent.FocusOut:
                    _commit(0)
                return False

        flt = _CellFilter(editor)
        editor._flt = flt
        editor.installEventFilter(flt)
        self._active_inline_editor = editor
        editor.show()
        editor.raise_()
        editor.setFocus()

    def _show_param_bounds_dialog(self, frame_id, button_name):
        """Compact right-click popover on Amp_0 / Centroid_0 / Sigma_0 to edit Min & Max bounds."""
        global df
        param = button_name.split('~')[1]
        line_id = np.int64(button_name.split('~')[0])
        _rowmask = ((np.int64(df['region_ID']) == frame_id) &
                    (np.int64(df['Line_ID']) == line_id))
        if not _rowmask.any():
            return
        _is_sigma = param.startswith('Sigma_0')
        _cen0 = df.loc[_rowmask, 'Centroid_0'].item()
        if _is_sigma:
            current_val = _fmt(sigma_wl_to_kms(df.loc[_rowmask, param].item(), _cen0))
        else:
            current_val = _fmt(df.loc[_rowmask, param].item())

        lo_col, hi_col = f'{param}_lowlim', f'{param}_highlim'
        lo_raw = df.loc[_rowmask, lo_col].item() if lo_col in df.columns else (0.0 if param != 'Centroid_0' else -np.inf)
        hi_raw = df.loc[_rowmask, hi_col].item() if hi_col in df.columns else np.inf
        if _is_sigma:
            lo_init = self._format_sigma_bound_kms(lo_raw, _cen0) or '0'
            hi_init = self._format_sigma_bound_kms(hi_raw, _cen0) or 'inf'
        else:
            lo_init = _fmt_param(lo_raw, lo_col) or ('-inf' if param == 'Centroid_0' else '0')
            hi_init = _fmt_param(hi_raw, hi_col) or 'inf'

        dialog = QDialog(self.viewer_window)
        dialog.setWindowTitle(f'{param} — Value & Bounds')
        form = QFormLayout(dialog)
        _unit = ' [km/s]' if _is_sigma else (f' [{wave_label()}]' if param == 'Centroid_0' else '')
        text_box_p = QLineEdit(current_val)
        min_box = QLineEdit(lo_init)
        max_box = QLineEdit(hi_init)
        form.addRow(f'Initial guess{_unit}:', text_box_p)
        form.addRow(f'Min bound{_unit}:', min_box)
        form.addRow(f'Max bound{_unit}:', max_box)
        hint = QLabel('Use -inf / inf for unbounded.')
        hint.setStyleSheet(f"color: #8b95a8; {ui_font_css('small')}")
        form.addRow(hint)

        def _save_all():
            self.on_submit(text_box_p, df, frame_id, button_name, button_type='line_param')
            cen_now = df.loc[_rowmask, 'Centroid_0'].item() if _rowmask.any() else _cen0
            for b_box, b_col in ((min_box, lo_col), (max_box, hi_col)):
                txt = b_box.text().strip()
                if not txt:
                    continue
                try:
                    entered_b = float(txt)
                except ValueError:
                    continue
                if _is_sigma and np.isfinite(entered_b):
                    store_b = sigma_kms_to_wl(entered_b, cen_now)
                    disp_b = _fmt_param(entered_b, b_col)
                else:
                    store_b = entered_b
                    disp_b = _fmt_param(entered_b, b_col)
                df.loc[_rowmask, b_col] = store_b
                self.update_button_value(frame_id, f'{line_id}~{b_col}', disp_b)
            main_btn = self.buttons_dict.get((frame_id, button_name))
            if main_btn is not None and _rowmask.any():
                self._style_line_param_button(main_btn, df.loc[_rowmask].iloc[0], param)
            if self._edit_mode():
                self.viewer_window._persist_edit_override()
            dialog.accept()

        btn_row = QHBoxLayout()
        ok_btn = QPushButton('Apply'); ok_btn.setDefault(True)
        ok_btn.clicked.connect(_save_all)
        text_box_p.returnPressed.connect(_save_all)
        min_box.returnPressed.connect(_save_all)
        max_box.returnPressed.connect(_save_all)
        cancel_btn = QPushButton('Cancel')
        cancel_btn.clicked.connect(dialog.reject)
        btn_row.addWidget(ok_btn); btn_row.addWidget(cancel_btn)
        form.addRow(btn_row)
        self._place_at_button(dialog, frame_id, button_name)
        min_box.setFocus()
        min_box.selectAll()
        dialog.exec_()

    def _resolve_target_button(self, frame_id, button_name):
        if button_name == 'sourcename':
            return getattr(self, 'source_name_button', None)
        if button_name == 'redshift':
            return getattr(self, 'source_redshift_button', None)
        if button_name == 'resolvingpower':
            return getattr(self, 'resolving_power_button', None)
        return self.buttons_dict.get((frame_id, button_name))

    def _place_at_button(self, widget, frame_id, button_name, dy=0):
        """Move a popup/dialog so it opens at the button that was clicked
        rather than centred on the panel (or at the top-left of the screen),
        clamped to stay fully on the screen it lands on."""
        widget.adjustSize()
        btn = self._resolve_target_button(frame_id, button_name)
        pos = (btn.mapToGlobal(btn.rect().topLeft())
               if (btn is not None and btn.isVisible()) else QCursor.pos())
        pos.setY(pos.y() + dy)
        scr = QGuiApplication.screenAt(pos) or QGuiApplication.primaryScreen()
        if scr is not None:
            g = scr.availableGeometry()
            pos.setX(min(max(pos.x(), g.left()), max(g.left(), g.right() + 1 - widget.width())))
            pos.setY(min(max(pos.y(), g.top()), max(g.top(), g.bottom() + 1 - widget.height())))
        widget.move(pos)

    def _popup_editor(self, frame_id, button_name, text=''):
        """A one-line editor that opens ON the button the user just clicked.

        These were bare `QLineEdit()` widgets with no parent. A parentless
        widget positions itself in SCREEN coordinates, so `setGeometry(200, 200,
        …)` put the box at an absolute (200, 200) — the top-left of the display,
        nowhere near the button — and the ones with no geometry at all landed on
        (0, 0). Parenting it here and giving it Qt.Popup keeps it above the
        panel, lets it be placed deliberately, and dismisses it on a click
        elsewhere.

        Falls back to the cursor position if the button cannot be located (a
        panel rebuild between click and popup, say).
        """
        box = QLineEdit(self.viewer_window)
        box.setWindowFlags(Qt.Popup)
        box.setText('' if text is None else str(text))
        box.selectAll()
        btn = self._resolve_target_button(frame_id, button_name)
        box.resize(max(ui_px(120), btn.width() if btn is not None else 0), ui_px(26))
        if btn is not None and btn.isVisible():
            pos = btn.mapToGlobal(btn.rect().topLeft())
        else:
            pos = QCursor.pos()
        # Show BEFORE clamping: a stylesheet or minimumSizeHint can enlarge the
        # box past the requested size, and that only settles once it is shown —
        # clamping against the requested size leaves it hanging off the edge.
        box.show()
        g = (QGuiApplication.screenAt(pos) or QGuiApplication.primaryScreen())
        if g is not None:
            g = g.availableGeometry()
            pos.setX(min(max(pos.x(), g.left()),
                         max(g.left(), g.right() + 1 - box.width())))
            pos.setY(min(max(pos.y(), g.top()),
                         max(g.top(), g.bottom() + 1 - box.height())))
        box.move(pos)
        box.raise_()
        box.setFocus()
        box.returnPressed.connect(box.hide)
        return box

    def on_submit(self, text_box, data_frame, frame_id, button_name, button_type):
        global df_cont, df, snrmap, snr_value
        """Submit the value from the text box, update the dataframe, and adjust related parameters."""
        
        if button_type == 'SNR':
            snr_value = np.float64(text_box.text())
            linewl = df.loc[(df['region_ID'].astype(int)==frame_id) &
                            (df['Line_ID'].astype(float)==float(button_name.split('~')[0]))]['Centroid_0']
            self.viewer_window.ax.cla()
            self.viewer_window.draw_image(FITS_DATA,cmap='gray',scale='linear',from_fits=True)
            # snrmap = self.calculate_snr_map(linewl, snr_value, search_window_factor=5, continuum_offset_factor=20, continuum_width_factor=30)
            snrmap = self.calculate_snr_map(linewl, snr_value, search_window_width=None, continuum_offset=None, continuum_width=None)
            self.update_button_value(frame_id, button_name, snr_value)
        if button_type == 'obs_button':
            new_value = np.float64(text_box.text()) if 'name' not in button_name else str(text_box.text())
            data_frame[button_name] = new_value
            self.update_button_value(frame_id, button_name, new_value)
            
        elif button_type == 'param_limit':
            param = button_name.split('~')[1]
            line_id = np.int64(button_name.split('~')[0])
            rowmask = (np.int64(df['region_ID']) == frame_id) & (np.int64(df['Line_ID']) == line_id)
            entered = np.float64(text_box.text())
            if param.startswith('Sigma_0'):
                # σ bounds are entered in km/s; store the Å equivalent
                cen0 = df.loc[rowmask, 'Centroid_0'].iloc[0]
                new_value = sigma_kms_to_wl(entered, cen0)
                display = _fmt_param(entered, param)
            else:
                new_value = entered
                display = _fmt_param(new_value, param)
            df.loc[rowmask, param] = new_value
            self.update_button_value(frame_id, button_name, display)
            
        elif button_type == 'line_param':
            try:
                entered = np.float64(text_box.text())
            except ValueError:
                print(f"Invalid value: {text_box.text()}")
                return
            param = button_name.split('~')[1]
            line_id = np.int64(button_name.split('~')[0])
            rowmask = (np.int64(df['region_ID']) == frame_id) & (np.int64(df['Line_ID']) == line_id)
            if param.startswith('Sigma_0'):
                # σ is entered in km/s; store the Å equivalent
                cen0 = df.loc[rowmask, 'Centroid_0'].iloc[0]
                new_value = sigma_kms_to_wl(entered, cen0)
                display = _fmt(entered)
            else:
                new_value = entered
                display = _fmt(new_value)
            df.loc[rowmask, param] = new_value
            self.update_button_value(frame_id, button_name, display)
            # Redraw the component curves to reflect the new initial guess
            vw = self.viewer_window
            for line in vw.spectrum_ax.lines[:]:
                if line.get_linestyle() in ('--', 'dashed'):
                    try: line.remove()
                    except ValueError: pass
            vw.gaussian_component_lines.clear()
            for actor in df_cont.loc[df_cont["region_ID"] == frame_id, 'lineactor']:
                if actor and actor in vw.spectrum_ax.lines:
                    try: actor.remove()
                    except ValueError: pass
            vw.rebuild_plot(region_ID=frame_id, from_file=False, show_init=True, show_fit=False, x=0, y=0)

        elif button_type == 'continuum_param':
            param = button_name.split('~')[1]
            raw = text_box.text()
            if param == 'Continuum Name':
                new_value = str(raw)
            else:
                try:
                    new_value = np.float64(raw)
                except ValueError:
                    print(f"Invalid value: {raw}")
                    return
            df_cont.loc[np.int64(df_cont['region_ID']) == frame_id, param] = new_value
            self.update_button_value(
                frame_id, button_name,
                new_value if param == 'Continuum Name' else _fmt(new_value))
            # Redraw this region's continuum + init curves to reflect the change
            vw = self.viewer_window
            for line in vw.spectrum_ax.lines[:]:
                if line.get_linestyle() in ('--', 'dashed'):
                    try: line.remove()
                    except ValueError: pass
            vw.gaussian_component_lines.clear()
            for actor in df_cont.loc[df_cont["region_ID"] == frame_id, 'lineactor']:
                if actor is not None and actor in vw.spectrum_ax.lines:
                    try: actor.remove()
                    except ValueError: pass
            vw.rebuild_plot(region_ID=frame_id, from_file=False, show_init=True, show_fit=False, x=0, y=0)

        elif button_type == 'stellar_param':
            param = button_name.split('~')[1]   # e.g. stellar_V_0
            try:
                new_value = np.float64(text_box.text())
            except ValueError:
                print(f"Invalid value: {text_box.text()}")
                return
            df_cont.loc[np.int64(df_cont['region_ID']) == frame_id, param] = new_value
            self.update_button_value(frame_id, button_name, _fmt(new_value))
            # Re-render the stellar baseline (no pPXF) for the current spaxel.
            vw = self.viewer_window
            cx = cy = 0
            if vw.current_spaxel is not None:
                cx, cy = int(vw.current_spaxel[0]), int(vw.current_spaxel[1])
            # Push the edit into this spaxel/region's cache so the baseline reflects it.
            # Ensure the cache exists first (parallel fits store kinematics only).
            vw._ensure_stellar_cache(cx, cy, int(np.int64(frame_id)))
            _cache = STELLAR_CACHE.get((cx, cy, int(np.int64(frame_id))))
            if _cache is not None:
                _ckey = {'stellar_V_0': 'V', 'stellar_sigma_0': 'sigma',
                         'stellar_scale_0': 'scale', 'stellar_h3_0': 'h3',
                         'stellar_h4_0': 'h4'}.get(param)
                if _ckey:
                    _cache[_ckey] = float(new_value)
            for line in vw.spectrum_ax.lines[:]:
                if line.get_linestyle() in ('--', 'dashed'):
                    try: line.remove()
                    except ValueError: pass
            vw.gaussian_component_lines.clear()
            for actor in df_cont.loc[df_cont["region_ID"] == frame_id, 'lineactor']:
                if actor is not None and actor in vw.spectrum_ax.lines:
                    try: actor.remove()
                    except ValueError: pass
            vw.rebuild_plot(region_ID=frame_id, from_file=False, show_init=True, show_fit=False, x=cx, y=cy)

        elif button_type == 'RestWavelength':
            new_value = ast.literal_eval(text_box.text())
            df.loc[(df['region_ID']==frame_id) &
                            (np.int64(df['Line_ID']==np.int64(button_name.split('~')[0]))),'Rest Wavelength'] = new_value
            self.update_button_value(frame_id, button_name, text_box.text())
        
        else:
            
            try:
                
                # Extract new value from the text box
                new_value = np.float64(text_box.text()) if 'Name' not in button_name else str(text_box.text())
        
                # Identify which parameter is being updated
                param = button_name.split('~')[1]
                
            except ValueError:
                print(f"Invalid input: {text_box.text()} is not valid for this column.")
        
                if button_type == 'continuum':
                    
                    # Directly update the dataframe with the new value
                    data_frame.loc[data_frame['region_ID'] == frame_id, param] = new_value
                    
                    # **Important**: Fetch updated values *after* setting the new value
                    x1 = data_frame.loc[data_frame['region_ID'] == frame_id, 'x1'].values[0]
                    x2 = data_frame.loc[data_frame['region_ID'] == frame_id, 'x2'].values[0]
                    slope = data_frame.loc[data_frame['region_ID'] == frame_id, 'Slope_0'].values[0]
                    intercept = data_frame.loc[data_frame['region_ID'] == frame_id, 'Intercept_0'].values[0]
    
        
                    # Adjust other values based on what changed
                    if param == 'x1' or param == 'x2':
                        # Ensure y1 and y2 remain fixed, update slope and intercept accordingly
                        y1 = slope * x1 + intercept
                        y2 = slope * x2 + intercept
                        slope = (y2 - y1) / (x2 - x1) if x1 != x2 else 0
                        intercept = y1 - slope * x1
            
                        # **Re-store slope & intercept in dataframe** after updating them
                        data_frame.loc[data_frame['region_ID'] == frame_id, 'Slope_0'] = slope
                        data_frame.loc[data_frame['region_ID'] == frame_id, 'Intercept_0'] = intercept
            
                    elif param == 'Slope_0':
                        # Recalculate y-values based on the new slope
                        y1 = slope * x1 + intercept
                        y2 = slope * x2 + intercept
            
                    elif param == 'Intercept_0':
                        # Recalculate y-values based on the new intercept
                        y1 = slope * x1 + intercept
                        y2 = slope * x2 + intercept
            
                    # **Ensure UI updates instantly**: Force refresh of button values
                    self.update_button_value(frame_id, 'continuum~x1', x1)
                    self.update_button_value(frame_id, 'continuum~x2', x2)
                    self.update_button_value(frame_id, 'continuum~Slope_0', slope)
                    self.update_button_value(frame_id, 'continuum~Intercept_0', intercept)
            
                    # **Redraw the updated line with correct values**
                    self.viewer_window.update_line_with_slope_intercept(x1, x2, slope, intercept)
        
            if button_type == 'line':
                df.loc[(df['region_ID'] == np.float64(frame_id)) & (df['Line_ID'] == np.float64(button_name.split('~')[0])), param] = new_value
                self.update_button_value(frame_id, button_name, new_value)
                df_cont.loc[(df_cont["region_ID"] == frame_id)]['lineactor'].item().remove()
                self.viewer_window.spectrum_canvas.draw_idle()  # Efficient redrawing
                self.viewer_window.rebuild_plot(frame_id, from_file=False,show_init=True,show_fit=False,x=0,y=0)
            
            if button_type == 'line_name':
                df.loc[(df['region_ID'] == np.float64(frame_id)) & (df['Line_ID'] == np.float64(button_name.split('~')[0])), param] = new_value
                print(f'frame id: {frame_id}, button name: {button_name}, new name: {new_value}')
                self.update_button_value(frame_id, button_name, new_value)
                df_cont.loc[(df_cont["region_ID"] == frame_id)]['lineactor'].item().remove()
                self.viewer_window.spectrum_canvas.draw_idle()  # Efficient redrawing
                self.viewer_window.rebuild_plot(frame_id, from_file=False,show_init=True,show_fit=False,x=0,y=0)
    
        # Hide the text box after submission
        if (button_type != 'line_name') & (button_type != 'SNR'):
            text_box.hide()

def load_pixmap(image_path):
    """Load QPixmap with proper error handling"""
    pixmap = QPixmap()
    if not pixmap.load(image_path):
        # Try alternative loading method
        with open(image_path, 'rb') as f:
            pixmap.loadFromData(f.read())
    if pixmap.isNull():
        raise ValueError(f"Failed to load image: {image_path}\n"
                       f"Supported formats: {', '.join(QPixmap.supportedImageFormats())}")
    return pixmap

def resource_path(relative_path):
    """Get absolute path to resource, works for dev and for PyInstaller"""
    try:
        # PyInstaller creates a temp folder and stores path in _MEIPASS
        base_path = Path(sys._MEIPASS)
    except Exception:
        base_path = Path(__file__).parent

    # Try multiple possible locations
    search_paths = [
        base_path / relative_path,
        base_path / 'Resources' / relative_path,
        Path.cwd() / relative_path
    ]
    
    for path in search_paths:
        if path.exists():
            print(f"Found resource at: {path}")
            return str(path)
    
    raise FileNotFoundError(f"Resource not found in any of: {search_paths}")
    
    
def load_stylesheet(app,filename):
    try:
        stylesheet_path = resource_path(filename)
        print(f"Loading stylesheet from: {stylesheet_path}")
        
        with open(stylesheet_path, "r") as f:
            style = f.read()
            app.setStyleSheet(scale_stylesheet(style))
    except Exception as e:
        print(f"Error loading stylesheet: {e}")
        # Fallback to basic dark theme
        app.setStyleSheet("""
            QWidget {
                background-color: #2b2b2b;
                color: #ffffff;
            }
        """)    
    
def main():
    """Entry point for Hypercube spectral analysis tool."""
    try:
        # High-DPI scaling must be requested before the QApplication exists.
        enable_high_dpi()
        app = QApplication(sys.argv)
        init_ui_scale(app)
        load_stylesheet(app, 'QDarkOrange_style.qss')
        try:                     # Dock / taskbar / window icon
            from PyQt5.QtGui import QIcon
            app.setWindowIcon(QIcon(resource_path('hypercube_icon.png')))
        except Exception as e:
            print(f"App icon not set: {e}")
        
        
        print("Application starting...")
        
        # Load splash image
        try:
            image_path = resource_path("hypercube_logo.png")
            print(f"Loading image from: {image_path}")
            
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image not found at: {image_path}")
            
            logo = load_pixmap(image_path).scaled(400, 340, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            # The logo is transparent: give the splash the app's own dark background.
            pixmap = QPixmap(logo.width() + 48, logo.height() + 48)
            pixmap.fill(QtGui.QColor('#14171f'))
            from PyQt5.QtGui import QPainter
            painter = QPainter(pixmap)
            painter.drawPixmap(24, 24, logo)
            painter.end()
            print("Image loaded successfully")
            
        except Exception as e:
            print(f"Image loading failed: {str(e)}")
            # Fallback to blank pixmap
            pixmap = QPixmap(400, 300)
            pixmap.fill(QtGui.QColor('#14171f'))
        
        
        # Show splash screen
        splash = QSplashScreen(pixmap, Qt.WindowStaysOnTopHint)
        splash.show()
        print("Splash screen shown")
        
        splash.raise_()
        splash.repaint()
        app.processEvents()
        print("Events processed")
        
        # Create main window
        print("Creating main window...")
        viewer = ViewerWindow()
        install_error_handler(viewer)
        
        # Set up transition
        def show_main_window():
            print("Closing splash and showing main window")
            splash.finish(viewer)
            viewer.show()
        
        QTimer.singleShot(100, show_main_window)
        print("Timer set")
        
        print("Entering main loop")
        sys.exit(app.exec_())
        
    except Exception as e:
        print(f"Fatal error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main()