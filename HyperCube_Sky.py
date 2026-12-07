"""Sky Layers — Aladin-style imaging and catalog layers behind/over the cube.

Qt-free (like HyperCube_SelfSky): geometry, the layer model, HiPS cutouts,
display normalisation and the view (rotate/flip) transform. HyperCube.py does
the drawing and the widgets. Design and staging: HyperCube_Sky_SPEC.md.

Coordinates. Every layer is positioned by an *extent* (x0, x1, y0, y1) in the
cube's ORIGINAL pixel coordinates (0-based, pixel centres on integers, edges at
±0.5, as matplotlib's imshow(origin='lower') draws them). Layer data are stored
in that orientation too. The current display rotation/flip is applied at draw
time by `view_image` / `view_points`, the same forward transform the cube image
gets (np.rot90 by k, then the flips), so layers stay registered whatever the
view. The manual registration nudge (`LayerStack.dx/dy`, cube pixels) is
applied in original coordinates before the view transform.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

USER_AGENT = 'HyperCube-SkyLayers'

# ── display: stretch limits + normalisation ──────────────────────────────────
# Percentile clip levels, shared with the cube's stretch menu (HyperCube.py
# delegates its _stretch_limits here).
STRETCH_PCT = {
    'minmax': (0, 100),
    '99.9%':  (0.05, 99.95),
    '99.5%':  (0.25, 99.75),
    '99%':    (0.5,  99.5),
    '98%':    (1,    99),
    '95%':    (2.5,  97.5),
}


def stretch_limits(data, name):
    """(vmin, vmax) for a named stretch: a percentile clip or DS9 'zscale'."""
    finite = np.asarray(data, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    if name == 'zscale':
        try:
            from astropy.visualization import ZScaleInterval
            vmin, vmax = ZScaleInterval().get_limits(finite)
            if vmax > vmin:
                return float(vmin), float(vmax)
        except Exception:
            pass
        name = '99%'
    lo, hi = STRETCH_PCT.get(name, (0.5, 99.5))
    return float(np.percentile(finite, lo)), float(np.percentile(finite, hi))


def normalize(data, stretch='99%', scale='Linear', brightness=0.0, contrast=1.0):
    """Display values in [0, 1]: clip to the stretch, apply the transfer
    function to the NORMALISED values (so Log/Asinh bend the same way whatever
    the data's magnitude), then brightness/contrast about the middle.

    Works for a 2-D image or an (ny, nx, 3) RGB array (one stretch over all
    channels, so colours keep their balance)."""
    d = np.asarray(data, dtype=np.float64)
    vmin, vmax = stretch_limits(d, stretch)
    span = vmax - vmin
    d = np.clip((d - vmin) / span, 0, 1) if span > 0 else np.zeros_like(d)
    if scale == 'Log':
        a = 1000.0
        d = np.log(a * d + 1.0) / np.log(a + 1.0)
    elif scale == 'Square root':
        d = np.sqrt(d)
    elif scale == 'Asinh':
        a = 0.1
        d = np.arcsinh(d / a) / np.arcsinh(1.0 / a)
    return np.clip((d - 0.5) * contrast + 0.5 + brightness, 0, 1)


def apply_bc(base, brightness=0.0, contrast=1.0):
    """Brightness/contrast on an already-normalised [0, 1] array — the last
    step of `normalize`, split out so it can change without re-normalising."""
    return np.clip((np.asarray(base, dtype=np.float64) - 0.5) * contrast + 0.5 + brightness, 0, 1)


def bc_clim(brightness=0.0, contrast=1.0):
    """(vmin, vmax) such that imshow(base, vmin, vmax) with a colormap shows
    exactly apply_bc(base, brightness, contrast). Lets a single-band layer
    change brightness/contrast by `set_clim` alone (instant, even for
    megapixel layers): u = (v − vmin)/(vmax − vmin) = (v − ½)c + ½ + b."""
    c = max(float(contrast), 1e-6)
    vmin = 0.5 - (0.5 + float(brightness)) / c
    return vmin, vmin + 1.0 / c


# ── view transform (rotate / flip), matching the cube image ──────────────────
def _forward(x, y, k, flip_h, flip_v, ny, nx):
    """Original cube coords -> display coords: np.rot90(k) then flips.
    Inverse of ViewerWindow._cube_transform_coords; continuous coordinates."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    k %= 4
    if k == 0:
        xd, yd = x, y
    elif k == 1:
        xd, yd = y, nx - 1 - x
    elif k == 2:
        xd, yd = nx - 1 - x, ny - 1 - y
    else:
        xd, yd = ny - 1 - y, x
    ny_r, nx_r = (nx, ny) if k in (1, 3) else (ny, nx)
    if flip_h:
        xd = nx_r - 1 - xd
    if flip_v:
        yd = ny_r - 1 - yd
    return xd, yd


def view_points(x, y, view):
    """Catalog / marker positions in original cube coords -> display coords.
    `view` = (k, flip_h, flip_v, (ny, nx) of the original cube)."""
    k, fh, fv, (ny, nx) = view
    return _forward(x, y, k, fh, fv, ny, nx)


def view_image(data, extent, view):
    """Rotate/flip a layer's array and extent exactly as the cube is drawn."""
    k, fh, fv, (ny, nx) = view
    arr = np.rot90(data, k=k % 4) if k % 4 else data
    if fh:
        arr = np.flip(arr, axis=1)
    if fv:
        arr = np.flip(arr, axis=0)
    x0, x1, y0, y1 = extent
    xd, yd = _forward([x0, x1], [y0, y1], k, fh, fv, ny, nx)
    return arr, (float(min(xd)), float(max(xd)), float(min(yd)), float(max(yd)))


# ── geometry: the cube's sky WCS and the grid a layer is fetched on ──────────
_WCS_KEYS = ('CRPIX1', 'CRPIX2', 'CRVAL1', 'CRVAL2', 'CDELT1', 'CDELT2', 'CTYPE1', 'CTYPE2',
             'CUNIT1', 'CUNIT2', 'CD1_1', 'CD1_2', 'CD2_1', 'CD2_2',
             'PC1_1', 'PC1_2', 'PC2_1', 'PC2_2', 'CROTA2', 'RADESYS', 'EQUINOX')


def cube_celestial_wcs(header, nx, ny):
    """The cube's 2-D celestial WCS from its (3-D) header."""
    from astropy.io.fits import Header
    from astropy.wcs import WCS
    h = Header(header)
    w = Header()
    w['NAXIS'] = 2
    w['WCSAXES'] = 2
    w['NAXIS1'] = int(nx)
    w['NAXIS2'] = int(ny)
    for key in _WCS_KEYS:
        if key in h:
            w[key] = h[key]
    wcs = WCS(w)
    wcs.pixel_shape = (int(nx), int(ny))
    return wcs


def sky_to_cube(header, nx, ny, ra, dec):
    """RA/Dec (ICRS degrees) -> original cube pixel coordinates (0-based)."""
    from astropy.coordinates import SkyCoord
    w = cube_celestial_wcs(header, nx, ny)
    x, y = w.world_to_pixel(SkyCoord(np.asarray(ra, float), np.asarray(dec, float), unit='deg'))
    return np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))


def field_grid(wcs2d, nx, ny, field_factor=3.0, oversample=1.0):
    """The grid a layer is fetched on: `field_factor` x the cube field per
    axis, at `oversample` pixels per cube pixel.

    Returns (wcs, (ny_big, nx_big), extent). `extent` is the field in original
    cube pixel coordinates; big pixel i sits at cube x = x0 + (i + 0.5)/k.
    With oversample=1 this is exactly the grid HyperCube has always used.
    """
    k = float(oversample)
    pad_x = int(round(nx * (field_factor - 1) / 2))
    pad_y = int(round(ny * (field_factor - 1) / 2))
    nx_big = int(round((nx + 2 * pad_x) * k))
    ny_big = int(round((ny + 2 * pad_y) * k))
    w = wcs2d.deepcopy()
    crpix = np.array(w.wcs.crpix, dtype=float)
    # Big pixel i (0-based) is at cube x = -pad - 0.5 + (i + 0.5)/k; solving
    # x - (crpix - 1) = (i - (crpix_big - 1))/k for crpix_big:
    w.wcs.crpix = [k * (crpix[0] - 1 + pad_x + 0.5) + 0.5,
                   k * (crpix[1] - 1 + pad_y + 0.5) + 0.5]
    if w.wcs.has_cd():
        w.wcs.cd = np.array(w.wcs.cd, dtype=float) / k
    else:
        w.wcs.cdelt = np.array(w.wcs.cdelt, dtype=float) / k
    w.pixel_shape = (nx_big, ny_big)
    extent = (-pad_x - 0.5, nx + pad_x - 0.5, -pad_y - 0.5, ny + pad_y - 0.5)
    return w, (ny_big, nx_big), extent


def cube_pixel_scale_arcsec(wcs2d):
    """Mean spatial pixel scale of a celestial WCS, arcsec."""
    from astropy.wcs.utils import proj_plane_pixel_scales
    return float(np.mean(np.abs(proj_plane_pixel_scales(wcs2d)))) * 3600.0


def native_oversample(cube_pix_arcsec, survey_pix_arcsec, base_shape, max_k=8.0, max_side=3000):
    """Pixels per cube pixel for a layer fetched at the survey's own resolution.

    k = cube pixel / survey pixel, clamped to [1, max_k], and lowered so neither
    side of the (field_factor-padded) grid `base_shape` exceeds `max_side`
    pixels — hips2fits caps the cutout size, and a huge layer slows every
    redraw. Never below 1: a coarse survey is not fetched coarser than the cube.
    """
    if not (survey_pix_arcsec and np.isfinite(survey_pix_arcsec) and survey_pix_arcsec > 0):
        return 1.0
    k = float(np.clip(cube_pix_arcsec / survey_pix_arcsec, 1.0, max_k))
    k = min(k, max_side / max(base_shape))
    return max(1.0, round(k, 2))


# ── on-disk cache (~/.hypercube/sky_cache, or $HYPERCUBE_SKY_CACHE) ───────────
def cache_dir():
    d = Path(os.environ.get('HYPERCUBE_SKY_CACHE', Path.home() / '.hypercube' / 'sky_cache'))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_key(*parts):
    return hashlib.sha1('\x1f'.join(str(p) for p in parts).encode()).hexdigest()[:24]


def _http_json(url, params, timeout=60):
    req = urllib.request.Request(url + '?' + urllib.parse.urlencode(params),
                                 headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# ── survey discovery (CDS MocServer: what Aladin's tree is built from) ───────
MOCSERVER = 'https://alasky.cds.unistra.fr/MocServer/query'
_SURVEY_FIELDS = ('ID,obs_title,obs_regime,obs_collection,em_min,em_max,hips_order,'
                  'hips_tile_format,hips_pixel_scale,hips_frame,client_category,'
                  'moc_sky_fraction,obs_description,hips_copyright,obs_copyright')
# Aladin's tree, low to high wavelength.
REGIMES = ('Gamma-ray', 'X-ray', 'UV', 'Optical', 'Infrared', 'Millimeter', 'Radio',
           'Gas-lines', 'Density maps', 'Outreach', 'Other')
_REGIME_ALIASES = {'X': 'X-ray', 'Xray': 'X-ray', 'X-ray': 'X-ray', 'Hubble': 'Optical',
                   'EUV': 'UV', 'Submillimeter': 'Millimeter', 'Sub-mm': 'Millimeter'}
# Second-level Aladin categories that are maps of catalogs/bibliography, not imaging.
_DENSITY = ('Simbad bibliography', 'GalaxyCounts', 'Constellations', 'GaiaDR2', 'GaiaDR3',
            'GaiaEDR3', 'VizieR vizMine', 'HiPS')


@dataclass
class Survey:
    """One HiPS image survey, as the MocServer describes it."""
    id: str
    title: str
    regime: str
    group: str
    em_min: float = float('nan')       # metres
    em_max: float = float('nan')
    pixscale_arcsec: float = float('nan')
    tile_format: str = ''
    sky_fraction: float = float('nan')
    frame: str = ''
    description: str = ''
    copyright: str = ''

    @property
    def is_colour(self):
        """Colour-only survey (PNG/JPEG tiles, no FITS)."""
        return 'fits' not in self.tile_format.lower()

    @property
    def fmt(self):
        return hips_format(self.id, self.tile_format)

    @property
    def band(self):
        return em_label(self.em_min, self.em_max)


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def _first(v):
    return v[0] if isinstance(v, list) and v else v


def survey_from_record(rec):
    """MocServer record -> Survey, placed in Aladin's regime/group tree."""
    cat = [p for p in str(_first(rec.get('client_category')) or '').split('/') if p]
    regime = group = None
    if len(cat) >= 2 and cat[0] == 'Image':
        lvl2 = cat[1]
        if lvl2 in _DENSITY or lvl2.startswith('Gaia'):
            regime, group = 'Density maps', lvl2
        else:
            regime = _REGIME_ALIASES.get(lvl2, lvl2)
            group = cat[2] if len(cat) >= 3 else lvl2
    elif cat and cat[0] == 'Ancillary':       # SIMBAD bibliography / Gaia / VizieR densities
        regime, group = 'Density maps', (cat[1] if len(cat) >= 2 else 'Ancillary')
    elif cat and cat[0] == 'Outreach':        # e.g. constellation art
        regime, group = 'Outreach', (cat[1] if len(cat) >= 2 else 'Outreach')
    if regime not in REGIMES:
        obs = str(_first(rec.get('obs_regime')) or '')
        if obs.startswith('HI ') or 'GHz' in obs:
            regime = 'Radio'
        else:
            regime = _REGIME_ALIASES.get(obs.split('/')[0], obs.split('/')[0])
        if regime not in REGIMES:
            regime = 'Other'
        group = group or str(_first(rec.get('obs_collection')) or '') or str(rec.get('ID', '')).split('/')[0]
    return Survey(
        id=str(rec.get('ID')), title=str(_first(rec.get('obs_title')) or rec.get('ID')),
        regime=regime, group=str(group or 'Other'),
        em_min=_f(_first(rec.get('em_min'))), em_max=_f(_first(rec.get('em_max'))),
        pixscale_arcsec=_f(_first(rec.get('hips_pixel_scale'))) * 3600.0,
        tile_format=str(_first(rec.get('hips_tile_format')) or ''),
        sky_fraction=_f(_first(rec.get('moc_sky_fraction'))),
        frame=str(_first(rec.get('hips_frame')) or ''),
        description=str(_first(rec.get('obs_description')) or ''),
        copyright=str(_first(rec.get('hips_copyright')) or _first(rec.get('obs_copyright')) or ''))


def discover_surveys(ra, dec, radius_deg, timeout=60, use_cache=True, max_age_days=7):
    """Every HiPS image survey whose coverage overlaps the circle — the list
    Aladin shows for a position. Cached on disk for `max_age_days`."""
    key = _cache_key('mocserver-image', round(ra, 4), round(dec, 4), round(radius_deg, 4))
    path = cache_dir() / f'surveys_{key}.json'
    if use_cache and path.exists() and time.time() - path.stat().st_mtime < max_age_days * 86400:
        rows = json.loads(path.read_text())
    else:
        rows = _http_json(MOCSERVER, dict(RA=ra, DEC=dec, SR=radius_deg, intersect='overlaps',
                                          dataproduct_type='image', fmt='json', get='record',
                                          fields=_SURVEY_FIELDS), timeout=timeout)
        path.write_text(json.dumps(rows))
    return [survey_from_record(r) for r in rows if r.get('ID')]


def survey_record(hips_id, timeout=30, use_cache=True):
    """One survey's metadata by ID (presets need its native pixel scale)."""
    path = cache_dir() / f'survey_{_cache_key(hips_id)}.json'
    if use_cache and path.exists():
        rows = json.loads(path.read_text())
    else:
        rows = _http_json(MOCSERVER, dict(ID=hips_id, get='record', fmt='json',
                                          fields=_SURVEY_FIELDS), timeout=timeout)
        path.write_text(json.dumps(rows))
    rows = rows if isinstance(rows, list) else [rows]
    return survey_from_record(rows[0]) if rows else None


def group_surveys(surveys):
    """{regime: {group: [Survey, …]}} in Aladin's regime order, groups by name,
    surveys by wavelength."""
    tree = {}
    for s in surveys:
        tree.setdefault(s.regime, {}).setdefault(s.group, []).append(s)
    out = {}
    for reg in REGIMES:
        if reg in tree:
            out[reg] = {g: sorted(v, key=lambda s: (np.nan_to_num(s.em_min, nan=np.inf), s.title))
                        for g, v in sorted(tree[reg].items(), key=lambda kv: kv[0].lower())}
    return out


def em_label(em_min, em_max):
    """Readable band for a wavelength range in metres: keV / nm / µm / mm / GHz."""
    lo, hi = _f(em_min), _f(em_max)
    if not np.isfinite(lo) and not np.isfinite(hi):
        return ''
    lo = lo if np.isfinite(lo) else hi
    hi = hi if np.isfinite(hi) else lo
    lo, hi = min(lo, hi), max(lo, hi)
    mid = np.sqrt(lo * hi)

    def num(v):     # 3 significant figures, never in e-notation
        return np.format_float_positional(float(v), precision=3, unique=False,
                                          fractional=False, trim='-')

    def rng(a, b, unit):
        return (num(a) + ' ' + unit if np.isclose(a, b, rtol=0.02)
                else num(a) + '–' + num(b) + ' ' + unit)
    if mid < 1e-8:                                   # X / gamma: photon energy
        e_hi, e_lo = 1.2398e-9 / lo, 1.2398e-9 / hi  # E[keV] = 1.2398 nm / λ
        if e_hi >= 1e3:
            return rng(e_lo / 1e3, e_hi / 1e3, 'MeV')
        return rng(e_lo, e_hi, 'keV')
    # Unit from the band's upper end, so a wide band reads 0.144–2.29 µm.
    if hi < 1e-6:
        return rng(lo * 1e9, hi * 1e9, 'nm')
    if hi < 1e-3:
        return rng(lo * 1e6, hi * 1e6, 'µm')
    if hi < 1e-1:
        return rng(lo * 1e3, hi * 1e3, 'mm')
    c = 299792458.0
    return rng(c / hi / 1e9, c / lo / 1e9, 'GHz')


# ── HiPS cutouts (CDS hips2fits) ─────────────────────────────────────────────
def hips_format(hips_id, tile_format=None):
    """'fits' when the survey serves FITS tiles, else 'jpg' (colour/PNG surveys).
    Stage 2 passes the MocServer `hips_tile_format`; without it, fall back to
    the old rule (Chandra/CXC colour surveys are PNG-only)."""
    if tile_format:
        return 'fits' if 'fits' in str(tile_format).lower() else 'jpg'
    u = str(hips_id).lower()
    return 'jpg' if ('cxc' in u or 'chandra' in u or 'color' in u or 'colour' in u) else 'fits'


def fetch_hips(hips_id, wcs, shape, fmt=None, use_cache=True):
    """A HiPS cutout on `wcs`/`shape`: float32 (ny, nx) for FITS surveys, uint8
    (ny, nx, 3) for colour surveys. Rows are bottom-first (FITS / origin='lower').
    hips2fits may ignore the requested size, so the result is resampled onto the
    grid with edge-aligned (grid_mode) interpolation, which keeps the footprint.
    Cached on disk by (survey, format, exact grid WCS, shape)."""
    fmt = fmt or hips_format(hips_id)
    key = _cache_key('hips2fits', hips_id, fmt, wcs.to_header_string(relax=True), tuple(shape))
    path = cache_dir() / f'hips_{key}.npy'
    if use_cache and path.exists():
        try:
            return np.load(path)
        except Exception:
            pass
    arr = _fetch_hips_uncached(hips_id, wcs, shape, fmt)
    try:
        np.save(path, arr)
    except Exception:
        pass
    return arr


def _fetch_hips_uncached(hips_id, wcs, shape, fmt):
    from astroquery.hips2fits import hips2fits
    res = hips2fits.query_with_wcs(hips=hips_id, wcs=wcs, format=fmt,
                                   min_cut=0.5, max_cut=99.5, stretch='linear')
    if fmt == 'fits':
        arr = np.asarray(res[0].data if hasattr(res, '__getitem__') else res.data, dtype=np.float32)
    else:
        arr = np.asarray(res)
        if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
            arr = np.moveaxis(arr, 0, -1)
        if arr.ndim == 3:
            arr = arr[..., :3]
        arr = np.flipud(arr)                      # image rows are top-first
    return resample_to(arr, shape)


def resample_to(arr, shape):
    """Bilinear, edge-aligned resample of a 2-D or (ny, nx, 3) array to `shape`."""
    ny, nx = shape
    if arr.shape[:2] == (ny, nx):
        return arr
    from scipy.ndimage import zoom
    zy, zx = ny / arr.shape[0], nx / arr.shape[1]
    factors = (zy, zx) + ((1.0,) if arr.ndim == 3 else ())
    out = zoom(arr.astype(np.float32), factors, order=1, grid_mode=True, mode='nearest')
    return np.clip(np.rint(out), 0, 255).astype(np.uint8) if arr.dtype == np.uint8 else out


# ── layers ───────────────────────────────────────────────────────────────────
def _new_id():
    return uuid.uuid4().hex[:10]


@dataclass
class ImageLayer:
    """An image on the sky. `data` is float32 (ny, nx) or uint8 (ny, nx, 3) RGB,
    in original cube orientation; `extent` in original cube pixel coords."""
    name: str
    data: np.ndarray
    extent: tuple
    source: dict = field(default_factory=dict)   # how it was made: {'kind': 'hips', 'id': ...}
    visible: bool = True
    opacity: float = 1.0
    cmap: str = 'gray'
    scale: str = 'Linear'
    stretch: str = '99%'
    brightness: float = 0.0
    contrast: float = 1.0
    id: str = field(default_factory=_new_id)
    kind: str = 'image'
    dx: float = 0.0        # this layer's own shift (cube px): corrects the IMAGE's
    dy: float = 0.0        # astrometry; LayerStack.dx/dy corrects the cube's

    @property
    def is_rgb(self):
        return self.data.ndim == 3

    def display(self):
        """Values to imshow: [0, 1] floats (2-D with `cmap`, or RGB)."""
        return normalize(self.data, self.stretch, self.scale, self.brightness, self.contrast)

    def to_dict(self):
        d = {k: getattr(self, k) for k in ('name', 'extent', 'source', 'visible', 'opacity',
                                            'cmap', 'scale', 'stretch', 'brightness',
                                            'contrast', 'id', 'kind', 'dx', 'dy')}
        d['extent'] = tuple(float(v) for v in self.extent)
        d['data'] = self.data if self.is_rgb else np.asarray(self.data, dtype=np.float32)
        return d

    @classmethod
    def from_dict(cls, d):
        keys = ('name', 'data', 'extent', 'source', 'visible', 'opacity', 'cmap', 'scale',
                'stretch', 'brightness', 'contrast', 'id', 'dx', 'dy')
        return cls(**{k: d[k] for k in keys if k in d})


def blank(v):
    """True for a missing catalog value: None, NaN, pandas NA, an empty string or an
    empty array (some catalogs keep a list of values in one cell)."""
    import pandas as pd
    if isinstance(v, (np.ndarray, list, tuple)):
        return len(np.ravel(v)) == 0
    return bool(pd.isna(v)) or not str(v).strip()


@dataclass
class CatalogLayer:
    """Catalog sources as markers. `table` is a DataFrame with every column the
    service returned; x/y are original cube pixel coords, row for row."""
    name: str
    table: object
    ra: np.ndarray
    dec: np.ndarray
    x: np.ndarray
    y: np.ndarray
    name_col: str = None
    info: list = field(default_factory=list)     # columns for the hover text
    source: dict = field(default_factory=dict)
    visible: bool = True
    opacity: float = 1.0
    color: str = '#facc15'
    marker: str = 'o'
    size: int = 9                                # marker diameter, points
    labels: bool = False
    dx: float = 0.0
    dy: float = 0.0
    id: str = field(default_factory=_new_id)
    kind: str = 'catalog'

    def __len__(self):
        return len(self.x)

    def label(self, i):
        v = self.table[self.name_col].iloc[i] if self.name_col else None
        return f'#{i + 1}' if blank(v) else ' '.join(str(v).split())

    def summary(self, i):
        """Hover text: name, then the main columns that have a value."""
        out = [self.label(i)]
        for c in self.info:
            v = self.table[c].iloc[i]
            if not blank(v):
                out.append(f'{c}: {v:.5g}' if isinstance(v, (float, np.floating)) else f'{c}: {v}')
        return '\n'.join(out)

    def locate(self, header, nx, ny):
        """Recompute x/y from RA/Dec (after the cube's WCS changed)."""
        self.x, self.y = sky_to_cube(header, nx, ny, self.ra, self.dec)

    def to_dict(self):
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d):
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class CubeLayer:
    """The cube image's place in the stack (it is drawn by HyperCube itself)."""
    opacity: float = 1.0
    visible: bool = True
    name: str = 'Cube'
    id: str = 'cube'
    kind: str = 'cube'

    def to_dict(self):
        return {'kind': 'cube', 'opacity': float(self.opacity), 'visible': bool(self.visible)}


class LayerStack:
    """Ordered layers, bottom (index 0) to top, with exactly one CubeLayer.

    `dx`, `dy` is the manual registration nudge (cube pixels) applied to every
    sky layer: it corrects the cube WCS, so it is shared. A layer's own dx/dy is
    added to it and corrects that layer alone. Catalogs always sit above the
    images, so a later image cannot hide them."""

    def __init__(self):
        self.layers = [CubeLayer()]
        self.dx = 0
        self.dy = 0

    # access
    @property
    def cube(self):
        return next(l for l in self.layers if l.kind == 'cube')

    def sky_layers(self):
        return [l for l in self.layers if l.kind != 'cube']

    def get(self, layer_id):
        return next((l for l in self.layers if l.id == layer_id), None)

    def index(self, layer_id):
        return next((i for i, l in enumerate(self.layers) if l.id == layer_id), None)

    def __len__(self):
        return len(self.layers)

    # edits
    def add(self, layer, where='below_cube'):
        """where='top': above everything, the cube included (what the GUI does
        for a newly added layer, as Aladin does). 'below_cube' (the default):
        directly beneath the cube, used when migrating an old session so its
        background stays where it was."""
        if where == 'top':
            self.layers.append(layer)
        else:
            self.layers.insert(self.index('cube'), layer)
        self._catalogs_on_top()
        return layer

    def _catalogs_on_top(self):
        self.layers.sort(key=lambda l: l.kind == 'catalog')      # stable

    def remove(self, layer_id):
        if layer_id != 'cube':
            self.layers = [l for l in self.layers if l.id != layer_id]

    def clear_sky(self):
        self.layers = [self.cube]

    def move(self, layer_id, step):
        """Move a layer `step` places up (+) or down (−) the stack."""
        i = self.index(layer_id)
        if i is None:
            return
        j = int(np.clip(i + step, 0, len(self.layers) - 1))
        if j != i:
            self.layers.insert(j, self.layers.pop(i))
            self._catalogs_on_top()

    def move_to(self, layer_id, gap):
        """Drop a layer into `gap` of the list as shown, top layer first: 0 = above
        the first row, n = below the last."""
        rows = self.layers[::-1]
        i = next((k for k, l in enumerate(rows) if l.id == layer_id), None)
        if i is None:
            return
        layer = rows.pop(i)
        rows.insert(gap - (gap > i), layer)
        self.layers = rows[::-1]
        self._catalogs_on_top()

    def shift_extents(self, dx, dy):
        """Fold a registration shift into every layer's position."""
        for l in self.sky_layers():
            if l.kind == 'image':
                x0, x1, y0, y1 = l.extent
                l.extent = (x0 + dx, x1 + dx, y0 + dy, y1 + dy)
            elif l.kind == 'catalog':
                l.x, l.y = l.x + dx, l.y + dy

    def zorder(self, i):
        """Matplotlib zorder for stack position i: within [0, 0.9], so every
        layer stays below the spaxel box, contours and labels (zorder >= 1)."""
        n = max(len(self.layers) - 1, 1)
        return 0.9 * i / n

    # sessions
    def to_session(self):
        return {'version': 1, 'dx': int(self.dx), 'dy': int(self.dy),
                'layers': [l.to_dict() for l in self.layers]}

    @classmethod
    def from_session(cls, d):
        st = cls()
        st.dx, st.dy = int(d.get('dx', 0)), int(d.get('dy', 0))
        layers = []
        for ld in d.get('layers', []):
            if ld.get('kind') == 'cube':
                layers.append(CubeLayer(opacity=float(ld.get('opacity', 1.0)),
                                        visible=bool(ld.get('visible', True))))
            elif ld.get('kind') == 'image':
                layers.append(ImageLayer.from_dict(ld))
            elif ld.get('kind') == 'catalog':
                layers.append(CatalogLayer.from_dict(ld))
        if not any(l.kind == 'cube' for l in layers):
            layers.append(CubeLayer())
        st.layers = layers
        return st

    @classmethod
    def from_legacy_background(cls, bkg):
        """A session saved before Sky Layers: its single `bkg` dict becomes one
        image layer under the cube, with the same display settings, nudge and
        cube opacity."""
        st = cls()
        if bkg is None or bkg.get('data') is None:
            return st
        data = np.asarray(bkg['data'])
        extent = bkg.get('extent')
        if extent is None:
            ny, nx = data.shape[:2]
            extent = (-0.5, nx - 0.5, -0.5, ny - 0.5)
        st.add(ImageLayer(
            name=bkg.get('label') or 'Background', data=data.astype(np.float32),
            extent=tuple(extent), source={'kind': 'legacy'},
            cmap=bkg.get('cmap', 'gray'), scale=bkg.get('scale', 'Linear'),
            stretch=bkg.get('stretch', '99%'), brightness=float(bkg.get('brightness', 0.0)),
            contrast=float(bkg.get('contrast', 1.0))))
        st.cube.opacity = float(bkg.get('opacity', 100)) / 100.0
        st.dx, st.dy = int(bkg.get('dx', 0)), int(bkg.get('dy', 0))
        return st


# The three surveys the old Background dialog offered, now quick presets.
# Referenced by HiPS ID, not URL: hips2fits resolves an ID to a working mirror.
# The old alaskybis.cds.unistra.fr URLs time out while CDS is degraded
# (2026-11), and the ID returns the same survey (r = 0.9998 against a saved
# HST-B background on the same grid, 2 s vs a 30 s timeout).
PRESETS = [
    ('HST I-band', 'CDS/P/HST/I', 'fits'),
    ('HST B-band', 'CDS/P/HST/B', 'fits'),
    ('Chandra X-ray (RGB)', 'cxc.harvard.edu/P/cda/hips/allsky/rgb', 'jpg'),
    ('DSS2 colour', 'CDS/P/DSS2/color', 'jpg'),
    ('Pan-STARRS colour', 'CDS/P/PanSTARRS/DR1/color-z-zg-g', 'jpg'),
    ('AllWISE colour', 'CDS/P/allWISE/color', 'jpg'),
]


def make_survey_layer(header, nx, ny, hips_id, name, fmt=None, pixscale_arcsec=None,
                      resolution='native', field_factor=3.0, use_cache=True):
    """Fetch one survey around the cube and return an ImageLayer (Qt-free, so a
    worker thread can run it).

    resolution='native': as fine as the survey itself, up to 8x the cube's
    pixels per axis and ≤3000 px a side (native_oversample). 'cube': the cube's
    own pixel grid (the pre-Sky-Layers behaviour). The survey's pixel scale is
    looked up on the MocServer if not given."""
    wcs2d = cube_celestial_wcs(header, nx, ny)
    k = 1.0
    if resolution == 'native':
        if pixscale_arcsec is None:
            try:
                rec = survey_record(hips_id)
                pixscale_arcsec = rec.pixscale_arcsec if rec else None
                fmt = fmt or (rec.fmt if rec else None)
            except Exception:
                pixscale_arcsec = None
        _, base_shape, _ = field_grid(wcs2d, nx, ny, field_factor, 1.0)
        k = native_oversample(cube_pixel_scale_arcsec(wcs2d), pixscale_arcsec, base_shape)
    wcs, shape, extent = field_grid(wcs2d, nx, ny, field_factor, k)
    fmt = fmt or hips_format(hips_id)
    data = fetch_hips(hips_id, wcs, shape, fmt, use_cache=use_cache)
    return ImageLayer(name=name, data=data, extent=extent,
                      source={'kind': 'hips', 'id': hips_id, 'format': fmt,
                              'field_factor': field_factor, 'oversample': k,
                              'survey_pix_arcsec': pixscale_arcsec, 'resolution': resolution})
