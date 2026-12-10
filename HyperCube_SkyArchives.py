"""Sky Layers, Stage 3: archival pointed images and local FITS files (Qt-free).

Search MAST, ESO, IRSA, Chandra and HEASARC for images covering the cube, fetch
one, and resample it onto the cube's field grid as an `ImageLayer`. Design and
the endpoint findings behind each adapter: HyperCube_Sky_SPEC.md.

Downloads are kept small where the archive allows it:
  * MAST HST/JWST mosaics (an ACS `_drc` is ~400 MB) are read by HTTP byte range
    — only the image rows covering the field;
  * HLA and Pan-STARRS have cutout services;
  * a MUSE cube (~3 GB) is replaced by its white-light image (~0.5 MB), listed
    as an auxiliary file in ESO's data link.
Everything else is downloaded whole, once, into the Sky Layers cache.
"""
from __future__ import annotations

import io
import os
import re
import time
import urllib.parse
from dataclasses import dataclass

import numpy as np

import HyperCube_Sky as hcsky

_HEADERS = {'User-Agent': hcsky.USER_AGENT}
_ESO_FILE = 'https://dataportal.eso.org/dataPortal/file/'
_MAST_FILE = 'https://mast.stsci.edu/api/v0.1/Download/file?uri='
BIG_DOWNLOAD_MB = 200.0        # the GUI asks before fetching more than this


@dataclass
class ArchiveImage:
    """One archival image a user can add as a layer."""
    archive: str
    collection: str
    instrument: str
    band: str
    url: str
    how: str = 'direct'          # direct | range | hla | ps1 | datalink
    exptime: float = float('nan')      # seconds
    mjd: float = float('nan')
    pixscale_arcsec: float = float('nan')
    size_mb: float = float('nan')      # of a whole-file download; nan = small / partial
    em_min: float = float('nan')       # metres
    em_max: float = float('nan')
    obs_id: str = ''
    title: str = ''
    is_cube: bool = False

    @property
    def name(self):
        return ' '.join(p for p in (self.collection, self.instrument, self.band) if p)

    @property
    def date(self):
        if not np.isfinite(self.mjd) or self.mjd <= 0:
            return ''
        from astropy.time import Time
        return Time(self.mjd, format='mjd').iso[:10]


# ── small helpers ────────────────────────────────────────────────────────────
def _num(v):
    """float, with masked / missing / non-numeric values as nan."""
    if v is None or np.ma.is_masked(v):
        return float('nan')
    try:
        return float(v)
    except (TypeError, ValueError):
        return float('nan')


def _txt(v):
    return '' if v is None or np.ma.is_masked(v) else str(v).strip()


def _session(timeout=25):
    """A requests session with a default timeout, for pyvo: a dropped ESO
    connection otherwise hangs for over a minute before it can be retried."""
    import requests

    class _S(requests.Session):
        def request(self, *a, **k):
            k['timeout'] = k.get('timeout') or timeout
            return super().request(*a, **k)
    s = _S()
    s.headers.update(_HEADERS)
    return s


def _retry(fn, tries=3, wait=1.5):
    """Archives drop connections now and then; try once more before failing."""
    for i in range(tries):
        try:
            return fn()
        except NotPartial:
            raise                       # a fact about the file, not a hiccup
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(wait)


# ── searches: each returns [ArchiveImage] for a circle on the sky ────────────
def search_mast(ra, dec, radius_deg):
    """Finished (calibration level ≥3), public HST / JWST / HLA / Pan-STARRS images."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.mast import Observations
    tab = Observations.query_region(SkyCoord(ra, dec, unit='deg'), radius=radius_deg * u.deg)
    return mast_rows(tab)


def mast_rows(tab):
    out = []
    for r in tab:
        coll, url = _txt(r['obs_collection']), _txt(r['dataURL'])
        if (_txt(r['dataproduct_type']) != 'image' or _num(r['calib_level']) < 3
                or _txt(r['dataRights']).upper() not in ('PUBLIC', '')):
            continue
        if coll in ('HST', 'JWST') and url.startswith('mast:') and url.endswith('.fits'):
            how, full = 'range', _MAST_FILE + urllib.parse.quote(url, safe=':/')
        elif coll == 'HLA' and 'dataset=' in url:
            how, full = 'hla', url
        elif coll == 'PS1' and url.endswith('.fits'):
            how, full = 'ps1', url
        else:
            continue          # catalogs (GALEX mcat, SDSS photoObj), TESS frames, …
        # MAST gives wavelengths in nm.
        out.append(ArchiveImage('MAST', coll, _txt(r['instrument_name']), _txt(r['filters']), full, how,
                                exptime=_num(r['t_exptime']), mjd=_num(r['t_min']),
                                em_min=_num(r['em_min']) * 1e-9, em_max=_num(r['em_max']) * 1e-9,
                                obs_id=_txt(r['obs_id']), title=_txt(r['obs_title'])))
    return out


def search_eso(ra, dec, radius_deg):
    """ESO Phase 3 images and IFU cubes (ALMA excluded: radio cubes)."""
    import pyvo
    q = ("SELECT TOP 1000 obs_collection, instrument_name, dataproduct_type, dp_id, access_url, "
         "access_estsize, em_min, em_max, s_pixel_scale, t_exptime, t_min, obs_title "
         f"FROM ivoa.ObsCore WHERE intersects(s_region, circle('', {ra:.6f}, {dec:.6f}, {radius_deg:.6f})) = 1 "
         "AND dataproduct_type IN ('image', 'cube') AND obs_collection <> 'ALMA'")
    tab = _retry(lambda: pyvo.dal.TAPService('https://archive.eso.org/tap_obs', session=_session(60)).run_sync(q).to_table())
    out = []
    for r in tab:
        cube = _txt(r['dataproduct_type']) == 'cube'
        out.append(ArchiveImage('ESO', _txt(r['obs_collection']), _txt(r['instrument_name']),
                                'white light' if cube else hcsky.em_label(_num(r['em_min']), _num(r['em_max'])),
                                # An image's file address follows from its ID; only a cube's
                                # white-light image needs ESO's (slow) data-link service.
                                _txt(r['access_url']) if cube else _ESO_FILE + _txt(r['dp_id']),
                                'datalink' if cube else 'direct', exptime=_num(r['t_exptime']),
                                mjd=_num(r['t_min']), pixscale_arcsec=_num(r['s_pixel_scale']),
                                size_mb=0.6 if cube else _num(r['access_estsize']) / 1000.0,
                                em_min=_num(r['em_min']), em_max=_num(r['em_max']),
                                obs_id=_txt(r['dp_id']), title=_txt(r['obs_title']), is_cube=cube))
    return out


def search_irsa(ra, dec, radius_deg):
    """IRSA mosaics: Spitzer, WISE, Herschel, 2MASS, SOFIA, GOALS … (level ≥3, science)."""
    import pyvo
    tab = _retry(lambda: pyvo.dal.SIA2Service('https://irsa.ipac.caltech.edu/SIA').search(
        pos=(ra, dec, radius_deg), calib_level=[3, 4], maxrec=5000).to_table())
    out = []
    for r in tab:
        if _txt(r['dataproduct_type']) != 'image' or _txt(r['dataproduct_subtype']) != 'science':
            continue
        if 'fits' not in _txt(r['access_format']).lower():
            continue
        out.append(ArchiveImage('IRSA', _txt(r['obs_collection']), _txt(r['instrument_name']),
                                _txt(r['energy_bandpassname']), _txt(r['access_url']), 'direct',
                                exptime=_num(r['t_exptime']), mjd=_num(r['t_min']),
                                pixscale_arcsec=_num(r['s_pixel_scale']),
                                size_mb=_num(r['access_estsize']) / 1000.0,
                                em_min=_num(r['em_min']), em_max=_num(r['em_max']),
                                obs_id=_txt(r['obs_id'])))
    return out


def search_chandra(ra, dec, radius_deg):
    """Chandra images from the CXC's own image service (no HEASARC needed)."""
    import pyvo
    res = _retry(lambda: pyvo.dal.SIAService('https://cda.harvard.edu/cxcsiap/queryImages').search(
        pos=(ra, dec), size=2 * radius_deg))
    out = []
    for r in res:
        if 'fits' not in _txt(r['imgfmt']).lower():
            continue
        scale = re.findall(r'[-+0-9.eE]+', _txt(r['imgscale']))
        pix = abs(float(scale[0])) * 3600.0 if scale else float('nan')
        out.append(ArchiveImage('Chandra', f"Chandra {_txt(r['obsid'])}", _txt(r['instrument']),
                                'centre image' if pix < 0.6 else 'full field', _txt(r['accref']), 'direct',
                                mjd=_num(r['date_obs']), pixscale_arcsec=pix, size_mb=_num(r['filesize']) / 1e6,
                                em_min=1.24e-10, em_max=2.5e-9, obs_id=_txt(r['obsid']),
                                title=_txt(r['name'])))
    return out


def search_heasarc(ra, dec, radius_deg):
    """XMM, Swift, NuSTAR … from HEASARC (Chandra comes from search_chandra)."""
    import pyvo
    q = ("SELECT TOP 1000 obs_collection, instrument_name, obs_id, t_exptime, t_min, em_min, em_max, "
         "access_url, access_estsize, target_name FROM ivoa.obscore WHERE dataproduct_type = 'image' AND "
         f"CONTAINS(POINT('ICRS', s_ra, s_dec), CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {max(radius_deg, 0.1):.6f})) = 1")
    tab = _retry(lambda: pyvo.dal.TAPService('https://heasarc.gsfc.nasa.gov/xamin/vo/tap')
                 .run_sync(q).to_table(), tries=4, wait=3)      # it returns 500/503 in spells
    return [ArchiveImage('HEASARC', _txt(r['obs_collection']), _txt(r['instrument_name']),
                         hcsky.em_label(_num(r['em_min']), _num(r['em_max'])), _txt(r['access_url']), 'datalink',
                         exptime=_num(r['t_exptime']), mjd=_num(r['t_min']),
                         size_mb=_num(r['access_estsize']) / 1e6, em_min=_num(r['em_min']),
                         em_max=_num(r['em_max']), obs_id=_txt(r['obs_id']), title=_txt(r['target_name']))
            for r in tab if 'Chandra' not in _txt(r['obs_collection'])
            # Not usable as layers: PNG previews, NuSTAR links (they resolve to
            # nothing) and XMM/RGS frames (dispersed spectra, not sky images).
            and '.png.' not in _txt(r['access_url'])
            and not any(k in _txt(r['obs_collection']) for k in ('NuSTAR', 'RGS'))]


ARCHIVES = {'MAST': search_mast, 'ESO': search_eso, 'IRSA': search_irsa,
            'Chandra': search_chandra, 'HEASARC': search_heasarc}


# ── sky-survey images that are also HiPS surveys ─────────────────────────────
# The archive browser is for pointed observations (HST, JWST, Spitzer, Herschel,
# ESO, Chandra, XMM …). The archives also return tiles / cutouts of the large
# sky surveys — Pan-STARRS from MAST, 2MASS / AllWISE / unWISE from IRSA, Planck
# inside IRSA's DustPedia collection — and every one of those is already offered,
# whole-field, by "Browse all surveys covering this field" (CDS MocServer HiPS).
# Listing them twice only buries the pointed data, so they are dropped here.
# Checked against what the archives return for a real field (IIIZw035): PS1
# GPC1, wise_allwise, wise_unwise, twomass_extsrc, herschel_dustpedia HFI/LFI.
_SURVEY_RULES = (
    # (label, test on 'collection instrument' lower-cased, or on the instrument)
    ('Pan-STARRS', lambda c, i: c == 'ps1' or 'panstarrs' in c),
    ('AllWISE / unWISE / WISE', lambda c, i: c.startswith('wise') or 'neowise' in c
                                            or i == 'wise'),
    ('2MASS', lambda c, i: c.startswith('twomass') or '2mass' in c or '2mass' in i),
    ('SDSS', lambda c, i: c.startswith('sdss') or i == 'sdss'),
    ('DSS', lambda c, i: c.startswith('dss')),
    ('GALEX', lambda c, i: c.startswith('galex') or i == 'galex'),
    ('Planck', lambda c, i: c.startswith('planck') or i in ('hfi', 'lfi')),
    ('IRAS / IRIS', lambda c, i: c.startswith(('iras', 'iris')) or i == 'iras'),
    ('AKARI all-sky', lambda c, i: c.startswith('akari') and 'fis' in i),
)


def survey_duplicate(img):
    """The name of the HiPS sky survey `img` is a piece of, or None for a
    pointed observation the survey browser does not offer."""
    c, i = img.collection.strip().lower(), img.instrument.strip().lower()
    for label, test in _SURVEY_RULES:
        if test(c, i):
            return label
    return None


# ── reading images ───────────────────────────────────────────────────────────
class NotPartial(Exception):
    """This file cannot be read in part (no byte ranges, or compressed): the whole
    file is needed. Network errors are NOT this, and must not trigger it."""


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file over HTTP byte ranges, with a block cache, so
    astropy can read a remote FITS file's headers without downloading it."""
    BLOCK = 1 << 18

    def __init__(self, url, timeout=90):
        import requests
        super().__init__()
        self._s = requests.Session()
        self._s.headers.update(_HEADERS)
        self.url, self._timeout, self._pos, self._blocks, self.transferred = url, timeout, 0, {}, 0
        r = self._s.get(url, headers={'Range': 'bytes=0-0'}, timeout=timeout, stream=True)
        total = r.headers.get('Content-Range', '').rpartition('/')[2]
        self.size = int(r.headers.get('Content-Length') or 0)
        r.close()
        r.raise_for_status()
        if r.status_code != 206 or not total.isdigit():
            e = NotPartial('the server does not send partial files')
            e.size = self.size
            raise e
        self.size = int(total)

    def fetch(self, start, n):
        """`n` bytes from `start`, in one request."""
        end = min(start + n, self.size) - 1
        def get():
            r = self._s.get(self.url, headers={'Range': f'bytes={start}-{end}'}, timeout=self._timeout)
            if r.status_code != 206:
                raise OSError(f'HTTP {r.status_code} for part of the file')
            return r
        r = _retry(get)
        self.transferred += len(r.content)
        return r.content

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self._pos

    def seek(self, off, whence=0):
        self._pos = {0: 0, 1: self._pos, 2: self.size}[whence] + off
        return self._pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self._pos
        n = max(0, min(n, self.size - self._pos))
        out = bytearray()
        while len(out) < n:
            b, off = divmod(self._pos, self.BLOCK)
            if b not in self._blocks:
                self._blocks[b] = self.fetch(b * self.BLOCK, self.BLOCK)
            chunk = self._blocks[b][off:off + n - len(out)]
            out += chunk
            self._pos += len(chunk)
        return bytes(out)

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[:len(data)] = data
        return len(data)


def pick_image_hdu(hdul, centre=None):
    """The HDU holding the picture: 2-D (or a cube) with a celestial WCS,
    preferring one that covers `centre` (multi-detector files keep one chip per
    extension), then one named SCI / DATA, then the first. Raises if none."""
    from astropy.io import fits
    best = None
    for i, h in enumerate(hdul):
        if not isinstance(h, (fits.PrimaryHDU, fits.ImageHDU, fits.CompImageHDU)):
            continue
        naxis = [n for n in h.shape if n > 1]
        ctype = f"{h.header.get('CTYPE1', '')}{h.header.get('CTYPE2', '')}".upper()
        if len(naxis) not in (2, 3) or not ('RA' in ctype or 'GLON' in ctype or 'DEC' in ctype):
            continue
        inside = True
        if centre is not None:
            try:
                x, y = _image_wcs(h, hdul).world_to_pixel(centre)
                inside = -0.5 <= x <= h.shape[-1] and -0.5 <= y <= h.shape[-2]
            except Exception:
                inside = False
        rank = (not inside, str(h.name).upper() not in ('SCI', 'DATA', 'IMAGE'), i)
        if best is None or rank < best[0]:
            best = (rank, h)
    if best is None:
        raise ValueError('no image with sky coordinates in this file')
    return best[1]


def _section(hdu, y0, y1, x0, x1, remote=None, max_planes=150):
    """Pixels [y0:y1, x0:x1] as float32. A cube becomes a white-light image: the
    median of up to `max_planes` evenly spaced channels."""
    if remote is not None:                      # one range request for the rows
        hd, info = hdu.header, hdu.fileinfo()
        dt = np.dtype({-32: '>f4', -64: '>f8', 16: '>i2', 32: '>i4', 8: 'u1'}[hd['BITPIX']])
        nx = hd['NAXIS1']
        start, n = info['datLoc'] + y0 * nx * dt.itemsize, (y1 - y0) * nx * dt.itemsize
        cached = hcsky.cache_dir() / f"rows_{hcsky._cache_key(remote.url, start, n)}.bin"
        buf = cached.read_bytes() if cached.exists() else b''
        if len(buf) != n:                       # tens of MB: keep it for next time
            buf = remote.fetch(start, n)
            cached.write_bytes(buf)
        arr = np.frombuffer(buf, dt).reshape(y1 - y0, nx)[:, x0:x1].astype(np.float32)
        return arr * float(hd.get('BSCALE', 1)) + float(hd.get('BZERO', 0))
    shape = hdu.shape
    if len([n for n in shape if n > 1]) == 3 and len(shape) == 3:
        planes = np.unique(np.linspace(0, shape[0] - 1, min(max_planes, shape[0])).astype(int))
        stack = np.stack([np.asarray(hdu.section[int(p), y0:y1, x0:x1], np.float32) for p in planes])
        stack[stack == 0] = np.nan              # off-detector voxels are exact zeros
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return np.nanmedian(stack, axis=0)
    lead = tuple(0 for _ in shape[:-2])
    return np.asarray(hdu.section[lead + (slice(y0, y1), slice(x0, x1))], np.float32)


# ── resampling onto the cube's field ─────────────────────────────────────────
def _source_coords(dst_wcs, dst_shape, src_wcs, step=16):
    """Source pixel (x, y) of every destination pixel. Evaluated on a coarse grid
    and interpolated: the mapping is smooth, and transforming millions of sky
    positions one by one takes tens of seconds."""
    from scipy.ndimage import map_coordinates
    ny, nx = dst_shape
    gy = np.append(np.arange(0, ny - 1, step), ny - 1).astype(float)
    gx = np.append(np.arange(0, nx - 1, step), nx - 1).astype(float)
    X, Y = np.meshgrid(gx, gy)
    sx, sy = src_wcs.world_to_pixel(dst_wcs.pixel_to_world(X, Y))
    iy = np.interp(np.arange(ny), gy, np.arange(gy.size))
    ix = np.interp(np.arange(nx), gx, np.arange(gx.size))
    II = np.meshgrid(iy, ix, indexing='ij')
    return (map_coordinates(np.asarray(sx, float), II, order=1, mode='nearest'),
            map_coordinates(np.asarray(sy, float), II, order=1, mode='nearest'))


def reproject(section, src_shape, src_wcs, dst_wcs, dst_shape):
    """Resample an image onto a destination grid. `section(y0, y1, x0, x1)` reads
    source pixels, so only the part that is needed is ever loaded. Blank pixels
    stay blank. When the source is much finer than the destination it is
    block-averaged first, so detail is averaged rather than skipped."""
    from scipy.ndimage import map_coordinates
    sx, sy = _source_coords(dst_wcs, dst_shape, src_wcs)
    ny, nx = src_shape
    ok = np.isfinite(sx) & np.isfinite(sy) & (sx > -1) & (sx < nx) & (sy > -1) & (sy < ny)
    if not ok.any():
        raise ValueError('the image does not cover this field')
    x0, x1 = max(int(sx[ok].min()) - 2, 0), min(int(sx[ok].max()) + 3, nx)
    y0, y1 = max(int(sy[ok].min()) - 2, 0), min(int(sy[ok].max()) + 3, ny)
    data = np.asarray(section(y0, y1, x0, x1), np.float32)
    sx, sy = sx - x0, sy - y0

    good = np.isfinite(data)
    wt, val = good.astype(np.float32), np.where(good, data, 0).astype(np.float32)
    ratio = hcsky.cube_pixel_scale_arcsec(dst_wcs) / hcsky.cube_pixel_scale_arcsec(src_wcs)
    f = int(ratio)
    if f >= 2:
        h, w = data.shape[0] // f * f, data.shape[1] // f * f
        if h and w:
            block = lambda a: a[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3))
            val, wt = block(val), block(wt)
            sx, sy = (sx + 0.5) / f - 0.5, (sy + 0.5) / f - 0.5
    kw = dict(order=1, mode='constant', cval=0.0, prefilter=False)
    v, w = map_coordinates(val, [sy, sx], **kw), map_coordinates(wt, [sy, sx], **kw)
    out = np.where(w > 0.5, v / np.maximum(w, 1e-6), np.nan).astype(np.float32)
    lit = np.isfinite(out) & (out != 0)
    if not lit.any():
        raise ValueError('the image is blank over this field')
    return out


def _image_wcs(hdu, hdul=None):
    """Celestial WCS of an image. Some old files (2MASS) pad CTYPE with the wrong
    number of dashes ('DEC---SIN'), which wcslib rejects."""
    from astropy.wcs import WCS
    hd = hdu.header.copy()
    for key in ('CTYPE1', 'CTYPE2'):
        m = re.fullmatch(r'(RA|DEC|GLON|GLAT)-+([A-Z]{3})', str(hd.get(key, '')).strip())
        if m:
            hd[key] = m.group(1).ljust(5, '-') + m.group(2)
    return WCS(hd, hdul).celestial


def _layer_from_hdu(hdul, header, nx, ny, name, source, resolution, remote=None, field_factor=3.0):
    """ImageLayer from an open FITS file, resampled onto the cube's field."""
    cube = hcsky.cube_celestial_wcs(header, nx, ny)
    hdu = pick_image_hdu(hdul, cube.pixel_to_world((nx - 1) / 2, (ny - 1) / 2))
    if remote is not None and (type(hdu).__name__ == 'CompImageHDU' or len(hdu.shape) != 2):
        e = NotPartial('compressed, or not a plain 2-D image')
        e.size = remote.size
        raise e
    src = _image_wcs(hdu, hdul if remote is None else None)
    pix = hcsky.cube_pixel_scale_arcsec(src)
    k = 1.0
    if resolution == 'native':
        _, base, _ = hcsky.field_grid(cube, nx, ny, field_factor, 1.0)
        k = hcsky.native_oversample(hcsky.cube_pixel_scale_arcsec(cube), pix, base)
    dst, shape, extent = hcsky.field_grid(cube, nx, ny, field_factor, k)
    data = reproject(lambda *b: _section(hdu, *b, remote=remote), hdu.shape[-2:], src, dst, shape)
    return hcsky.ImageLayer(name=name, data=data, extent=extent, scale='Asinh',
                            source=dict(source, oversample=k, survey_pix_arcsec=pix, resolution=resolution))


def local_fits_layer(path, header, nx, ny, resolution='native'):
    """A FITS image (or cube, as white light) from disk as a layer."""
    from astropy.io import fits
    with fits.open(path, memmap=True) as hdul:
        return _layer_from_hdu(hdul, header, nx, ny, os.path.basename(str(path)),
                               {'kind': 'file', 'id': str(path)}, resolution)


# ── fetching an archive image ────────────────────────────────────────────────
def download(url, progress=None):
    """Download `url` once into the cache; returns the local path."""
    import requests
    folder = hcsky.cache_dir() / 'files'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (hcsky._cache_key(url) + '.fits')
    if path.exists():
        return path
    tmp = path.with_suffix(f'.part{os.getpid()}_{time.time_ns()}')
    try:
        with requests.get(url, headers=_HEADERS, stream=True, timeout=90) as r:
            r.raise_for_status()
            total, got = int(r.headers.get('Content-Length') or 0), 0
            with open(tmp, 'wb') as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
                    got += len(chunk)
                    if progress is not None:
                        progress(got, total)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def resolve_datalink(url, want_whitelight=False):
    """The FITS file behind a data-link URL. For an IFU cube, its white-light
    image: the smallest auxiliary FITS file (ESO lists it beside the cube)."""
    import pyvo
    tab = _retry(lambda: pyvo.dal.adhoc.DatalinkResults.from_result_url(url, session=_session(45)).to_table())
    rows = [(_txt(r['semantics']), _num(r['content_length']), _txt(r['access_url'])) for r in tab
            if 'fits' in _txt(r['content_type']).lower() and _txt(r['access_url'])]
    if want_whitelight:
        aux = sorted((n, u) for s, n, u in rows if s == '#auxiliary' and np.isfinite(n))
        if not aux:
            raise ValueError('no white-light image is published for this cube')
        return aux[0][1]
    for sem, _n, u in rows:
        if sem == '#this':
            return u
    raise ValueError('the archive lists no FITS image for this observation')


def _cutout_url(img, ra, dec, fov_deg):
    """HLA / Pan-STARRS cutout of the field (sizes are in native pixels)."""
    if img.how == 'ps1':
        path = urllib.parse.urlparse(img.url).path
        return ('http://ps1images.stsci.edu/cgi-bin/fitscut.cgi?' + urllib.parse.urlencode(
            dict(red=path, ra=ra, dec=dec, size=min(int(fov_deg * 3600 / 0.25) + 8, 6000), format='fits')))
    ds = re.sub(r'_(drz|drc)\.fits$', '', img.url.split('dataset=')[1])
    return ('https://hla.stsci.edu/cgi-bin/fitscut.cgi?' + urllib.parse.urlencode(
        dict(red=ds, ra=ra, dec=dec, size=min(int(fov_deg * 3600 / 0.04) + 8, 6000), format='fits')))


def archive_layer(img, header, nx, ny, resolution='native', progress=None):
    """Fetch an ArchiveImage and return it as an ImageLayer on the cube's field."""
    from astropy.io import fits
    src = {'kind': 'archive', 'id': img.url, 'archive': img.archive, 'obs_id': img.obs_id}
    args = (header, nx, ny, img.name, src, resolution)
    if img.how == 'range':
        try:
            remote = _retry(lambda: HttpRangeFile(img.url))
            if remote.read(6) != b'SIMPLE':       # e.g. gzipped
                e = NotPartial('compressed')
                e.size = remote.size
                raise e
            remote.seek(0)
            with fits.open(remote, memmap=False, lazy_load_hdus=True) as hdul:
                return _layer_from_hdu(hdul, *args, remote=remote)
        except NotPartial as e:                   # whole file below, unless it is huge
            mb = getattr(e, 'size', 0) / 1e6
            if mb > BIG_DOWNLOAD_MB:
                raise RuntimeError(f'only available as a whole {mb:.0f} MB file ({e}). Download it '
                                   f'from {img.archive} and add it with "Local FITS…"') from e
    url = img.url
    if img.how == 'datalink':
        url = resolve_datalink(url, want_whitelight=img.is_cube)
    elif img.how in ('hla', 'ps1'):
        cube = hcsky.cube_celestial_wcs(header, nx, ny)
        c = cube.pixel_to_world((nx - 1) / 2, (ny - 1) / 2).icrs
        # Diagonal of the 3x field: covers it at any orientation.
        fov = 3 * np.hypot(nx, ny) * hcsky.cube_pixel_scale_arcsec(cube) / 3600
        url = _cutout_url(img, c.ra.deg, c.dec.deg, fov)
    with fits.open(download(url, progress), memmap=True) as hdul:
        return _layer_from_hdu(hdul, *args)
