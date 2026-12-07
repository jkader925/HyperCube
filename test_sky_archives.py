"""HyperCube_SkyArchives (Sky Layers, Stage 3): resampling, partial reads, file
handling and search-row parsing. Offline: a local server stands in for archives."""
import http.server
import threading

import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

import HyperCube_Sky as HS
import HyperCube_SkyArchives as HA


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv('HYPERCUBE_SKY_CACHE', str(tmp_path / 'cache'))


def make_wcs(scale, rot=0.0, crpix=(50.5, 50.5), crval=(150.0, 2.0), ctype=('RA---TAN', 'DEC--TAN')):
    w = WCS(naxis=2)
    t, s = np.radians(rot), scale / 3600
    w.wcs.ctype, w.wcs.crval, w.wcs.crpix = list(ctype), list(crval), list(crpix)
    w.wcs.cd = [[-s * np.cos(t), s * np.sin(t)], [s * np.sin(t), s * np.cos(t)]]
    return w


def star_image(w, shape, sky, fwhm_arcsec=1.2):
    x, y = w.world_to_pixel(sky)
    sig = fwhm_arcsec / 2.355 / HS.cube_pixel_scale_arcsec(w)
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (1 + 100 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig ** 2))).astype('f4')


def cube_header(scale=0.3, n=60):
    h = make_wcs(scale, crpix=(n / 2 + .5, n / 2 + .5)).to_header()
    return h, n, n


def peak(layer):
    """Centroid of the star in original cube pixel coordinates."""
    k, (x0, _, y0, _) = layer.source['oversample'], layer.extent
    d = np.nan_to_num(layer.data) - 1
    d[d < 20] = 0
    yy, xx = np.mgrid[:d.shape[0], :d.shape[1]]
    return x0 + ((xx * d).sum() / d.sum() + .5) / k, y0 + ((yy * d).sum() / d.sum() + .5) / k


@pytest.mark.parametrize('resolution', ['native', 'cube'])
@pytest.mark.parametrize('scale,rot', [(0.3, 0), (0.05, 37), (0.05, 200), (0.25, -90), (1.0, 15)])
def test_star_lands_on_the_right_cube_pixel(tmp_path, scale, rot, resolution):
    h, nx, ny = cube_header()
    cube = HS.cube_celestial_wcs(h, nx, ny)
    sky = cube.pixel_to_world(21.0, 37.0)
    n = int(80 / scale) if scale < 0.3 else 400
    src = make_wcs(scale, rot, crpix=(n / 2, n / 2 + 7))
    fits.PrimaryHDU(star_image(src, (n, n), sky, 2.0), src.to_header()).writeto(tmp_path / 'a.fits')
    x, y = peak(HA.local_fits_layer(tmp_path / 'a.fits', h, nx, ny, resolution))
    assert (x, y) == pytest.approx((21.0, 37.0), abs=0.05)


def test_blank_pixels_stay_blank_and_no_overlap_is_an_error(tmp_path):
    h, nx, ny = cube_header()
    src = make_wcs(0.3, crpix=(100, 100))
    img = np.ones((200, 200), 'f4')
    img[:, :100] = np.nan
    fits.PrimaryHDU(img, src.to_header()).writeto(tmp_path / 'half.fits')
    d = HA.local_fits_layer(tmp_path / 'half.fits', h, nx, ny).data
    assert 0.3 < np.isfinite(d).mean() < 0.7 and np.nanmax(np.abs(d - 1)) < 1e-5
    far = make_wcs(0.3, crval=(151.0, 2.0))
    fits.PrimaryHDU(np.ones((50, 50), 'f4'), far.to_header()).writeto(tmp_path / 'far.fits')
    with pytest.raises(ValueError, match='does not cover'):
        HA.local_fits_layer(tmp_path / 'far.fits', h, nx, ny)


def test_cube_collapses_to_white_light(tmp_path):
    h, nx, ny = cube_header()
    cube = HS.cube_celestial_wcs(h, nx, ny)
    star = star_image(cube, (ny, nx), cube.pixel_to_world(30.0, 20.0), 2.0)
    data = np.repeat(star[None], 300, axis=0)
    data[7] = 1e6                                     # one bad channel must not matter
    hd = cube.to_header()
    hd['CTYPE3'], hd['CRVAL3'], hd['CDELT3'], hd['CRPIX3'], hd['CUNIT3'] = 'WAVE', 5e-7, 1e-10, 1, 'm'
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data, hd, name='DATA')]).writeto(tmp_path / 'c.fits')
    assert peak(HA.local_fits_layer(tmp_path / 'c.fits', h, nx, ny, 'cube')) == pytest.approx((30, 20), abs=.05)


def test_picks_the_detector_covering_the_field(tmp_path):
    h, nx, ny = cube_header()
    chips = [fits.ImageHDU(np.full((50, 50), float(i + 1), 'f4'),
                           make_wcs(0.3, crpix=(25 - 80 * i + 80, 25)).to_header()) for i in range(3)]
    fits.HDUList([fits.PrimaryHDU()] + chips).writeto(tmp_path / 'm.fits')
    assert np.nanmedian(HA.local_fits_layer(tmp_path / 'm.fits', h, nx, ny).data) == 2.0


def test_odd_ctype_padding_is_accepted():
    hd = make_wcs(1.0, ctype=('RA---SIN', 'DEC--SIN')).to_header()
    hd['CTYPE1'], hd['CTYPE2'] = 'RA---SIN', 'DEC---SIN'               # 2MASS
    w = HA._image_wcs(fits.PrimaryHDU(np.zeros((5, 5)), hd))
    assert list(w.wcs.ctype) == ['RA---SIN', 'DEC--SIN']


class _Ranges(http.server.BaseHTTPRequestHandler):
    blob, ranges = b'', True

    def do_GET(self):
        rng = self.headers.get('Range') if self.ranges else None
        a, b = (0, len(self.blob) - 1)
        if rng:
            a, b = (int(v) for v in rng.split('=')[1].split('-'))
            b = min(b, len(self.blob) - 1)
        self.send_response(206 if rng else 200)
        if rng:
            self.send_header('Content-Range', f'bytes {a}-{b}/{len(self.blob)}')
        self.send_header('Content-Length', str(b - a + 1))
        self.end_headers()
        self.wfile.write(self.blob[a:b + 1])

    def log_message(self, *a): pass


@pytest.mark.parametrize('ranges', [True, False])
def test_remote_image_partial_read_matches_whole_file(tmp_path, ranges, monkeypatch):
    h, nx, ny = cube_header()
    cube = HS.cube_celestial_wcs(h, nx, ny)
    src = make_wcs(0.1, 20, crpix=(1000, 1000))
    img = star_image(src, (2000, 2000), cube.pixel_to_world(25.0, 33.0), 2.0)
    path = tmp_path / 'big.fits'
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(img, src.to_header(), name='SCI')]).writeto(path)
    monkeypatch.setattr(_Ranges, 'blob', path.read_bytes())
    monkeypatch.setattr(_Ranges, 'ranges', ranges)
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _Ranges)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    moved = []
    fetch = HA.HttpRangeFile.fetch
    monkeypatch.setattr(HA.HttpRangeFile, 'fetch', lambda self, a, n: moved.append(n) or fetch(self, a, n))
    try:
        im = HA.ArchiveImage('T', 'HST', 'ACS', 'F1', f'http://127.0.0.1:{srv.server_port}/big.fits', 'range')
        got = HA.archive_layer(im, h, nx, ny)
    finally:
        srv.shutdown()
    want = HA.local_fits_layer(path, h, nx, ny)
    assert np.allclose(got.data, want.data, equal_nan=True)
    if ranges:
        assert 0 < sum(moved) < 0.75 * path.stat().st_size      # only part of the file moved
    else:
        assert not moved                                         # fell back to a whole download


def test_mast_rows_keep_only_finished_public_images():
    base = dict(dataproduct_type='image', calib_level=3, dataRights='PUBLIC', instrument_name='ACS/WFC',
                filters='F814W', t_exptime=100.0, t_min=53000.0, em_min=700.0, em_max=950.0,
                obs_id='x', obs_title='t')
    rows = [dict(base, obs_collection='HST', dataURL='mast:HST/product/a_drc.fits'),
            dict(base, obs_collection='HST', dataURL='mast:HST/product/raw.fits', calib_level=1),
            dict(base, obs_collection='JWST', dataURL='mast:JWST/product/b_i2d.fits', dataRights='EXCLUSIVE_ACCESS'),
            dict(base, obs_collection='SDSS', dataURL='mast:SDSS/photoObj-1.fits'),
            dict(base, obs_collection='PS1', dataURL='http://ps1images.stsci.edu/r/a.fits')]
    got = HA.mast_rows(Table(rows))
    assert [(g.collection, g.how) for g in got] == [('HST', 'range'), ('PS1', 'ps1')]
    assert got[0].url.startswith('https://mast.stsci.edu/') and got[0].em_min == pytest.approx(7e-7)
    assert got[0].date == '2003-12-27'
