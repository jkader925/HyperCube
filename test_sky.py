"""HyperCube_Sky (Sky Layers, Stage 1): view transform, grid geometry, layer
stack, sessions and migration of pre-Sky-Layers sessions. Offline."""
import itertools

import numpy as np
import pytest

import HyperCube_Sky as HS

VIEWS = list(itertools.product(range(4), (False, True), (False, True)))


def cube_view(img, k, fh, fv):
    """How HyperCube draws the cube (ViewerWindow._cube_get_transformed_data)."""
    out = np.rot90(img, k=k) if k else img
    if fh:
        out = np.fliplr(out)
    if fv:
        out = np.flipud(out)
    return out


@pytest.mark.parametrize('k,fh,fv', VIEWS)
def test_layer_on_cube_grid_transforms_like_the_cube(k, fh, fv):
    rng = np.random.default_rng(0)
    img = rng.random((7, 11))                        # non-square: catches swapped axes
    extent = (-0.5, 11 - 0.5, -0.5, 7 - 0.5)
    arr, ext = HS.view_image(img, extent, (k, fh, fv, img.shape))
    want = cube_view(img, k, fh, fv)
    assert np.array_equal(arr, want)
    ny, nx = want.shape
    assert ext == (-0.5, nx - 0.5, -0.5, ny - 0.5)   # same footprint as the cube image


@pytest.mark.parametrize('k,fh,fv', VIEWS)
def test_padded_oversampled_layer_keeps_a_feature_registered(k, fh, fv):
    """A bright spot at cube pixel (x, y) in a padded, 2x-oversampled layer must
    be drawn exactly where the cube's own pixel (x, y) is drawn."""
    ny, nx, pad, s = 7, 11, 3, 2
    x, y = 2, 5
    extent = (-pad - 0.5, nx + pad - 0.5, -pad - 0.5, ny + pad - 0.5)
    layer = np.zeros(((ny + 2 * pad) * s, (nx + 2 * pad) * s))
    layer[(y + pad) * s:(y + pad + 1) * s, (x + pad) * s:(x + pad + 1) * s] = 1.0
    arr, (x0, x1, y0, y1) = HS.view_image(layer, extent, (k, fh, fv, (ny, nx)))
    rows, cols = np.nonzero(arr)
    px = (x1 - x0) / arr.shape[1]
    py = (y1 - y0) / arr.shape[0]
    cx = x0 + (cols.mean() + 0.5) * px
    cy = y0 + (rows.mean() + 0.5) * py
    cube = np.zeros((ny, nx)); cube[y, x] = 1
    r2, c2 = np.nonzero(cube_view(cube, k, fh, fv))
    assert (cx, cy) == pytest.approx((c2[0], r2[0]))
    xd, yd = HS.view_points(x, y, (k, fh, fv, (ny, nx)))
    assert (float(xd), float(yd)) == pytest.approx((c2[0], r2[0]))


def _wcs(nx=40, ny=30, rot_deg=20.0, cd=True):
    from astropy.wcs import WCS
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    w.wcs.crval = [206.1756, 55.8869]
    w.wcs.crpix = [17.3, 12.8]
    s = 0.3 / 3600
    t = np.radians(rot_deg)
    m = np.array([[-s * np.cos(t), s * np.sin(t)], [s * np.sin(t), s * np.cos(t)]])
    if cd:
        w.wcs.cd = m
    else:
        w.wcs.cdelt = [-s, s]
    w.pixel_shape = (nx, ny)
    return w


@pytest.mark.parametrize('k', [1.0, 2.0, 4.0])
@pytest.mark.parametrize('cd', [True, False])
def test_field_grid_maps_back_onto_the_cube_wcs(k, cd):
    w = _wcs(cd=cd)
    big, (nyb, nxb), (x0, x1, y0, y1) = HS.field_grid(w, 40, 30, field_factor=3.0, oversample=k)
    assert (nyb, nxb) == (round(90 * k), round(120 * k))
    assert (x0, x1, y0, y1) == (-40.5, 79.5, -30.5, 59.5)
    for i, j in ((0, 0), (nxb - 1, nyb - 1), (nxb // 3, nyb // 2)):
        x = x0 + (i + 0.5) / k                       # cube coordinate of big pixel i
        y = y0 + (j + 0.5) / k
        a = big.pixel_to_world(i, j)
        b = w.pixel_to_world(x, y)
        assert a.separation(b).to_value('arcsec') < 1e-6


def test_oversample_one_is_the_historical_grid():
    w = _wcs()
    big, shape, _ = HS.field_grid(w, 40, 30, oversample=1.0)
    assert list(big.wcs.crpix) == pytest.approx([17.3 + 40, 12.8 + 30])
    assert shape == (90, 120)


def test_normalize_range_and_rgb():
    rng = np.random.default_rng(1)
    g = HS.normalize(rng.normal(size=(20, 20)), '99%', 'Asinh', 0.1, 1.5)
    assert g.min() >= 0 and g.max() <= 1
    rgb = HS.normalize(rng.integers(0, 255, (5, 5, 3)).astype(np.uint8), 'minmax')
    assert rgb.shape == (5, 5, 3) and rgb.min() == 0 and rgb.max() == 1


def test_stack_order_add_move_remove():
    st = HS.LayerStack()
    a = st.add(HS.ImageLayer('A', np.zeros((2, 2)), (0, 1, 0, 1)))
    b = st.add(HS.ImageLayer('B', np.zeros((2, 2)), (0, 1, 0, 1)))
    assert [l.name for l in st.layers] == ['A', 'B', 'Cube']    # newest directly under the cube
    st.move(a.id, +5)
    assert [l.name for l in st.layers] == ['B', 'Cube', 'A']    # clamped to the top
    st.remove('cube')                                           # the cube cannot be removed
    st.remove(b.id)
    assert [l.name for l in st.layers] == ['Cube', 'A']
    assert 0 <= st.zorder(0) < st.zorder(1) <= 0.9
    st.shift_extents(2, -1)
    assert st.get(a.id).extent == (2, 3, -1, 0)


def test_session_round_trip_keeps_rgb_and_settings():
    st = HS.LayerStack()
    st.add(HS.ImageLayer('rgb', np.arange(12, dtype=np.uint8).reshape(2, 2, 3), (0, 1, 0, 1),
                         opacity=0.4, scale='Log'))
    st.add(HS.ImageLayer('g', np.ones((3, 4)), (-1, 3, -1, 2), cmap='magma', visible=False))
    st.cube.opacity = 0.6
    st.dx, st.dy = 3, -2
    back = HS.LayerStack.from_session(st.to_session())
    assert [l.kind for l in back.layers] == ['image', 'image', 'cube']
    assert back.layers[0].data.dtype == np.uint8 and back.layers[0].is_rgb
    assert back.layers[0].opacity == 0.4 and back.layers[0].scale == 'Log'
    assert back.layers[1].cmap == 'magma' and not back.layers[1].visible
    assert back.cube.opacity == 0.6 and (back.dx, back.dy) == (3, -2)


def test_legacy_background_session_migrates_to_one_layer():
    bkg = {'data': np.ones((9, 12)), 'extent': (-4.5, 7.5, -3.5, 5.5), 'label': 'HST I-band',
           'cmap': 'viridis', 'scale': 'Asinh', 'stretch': 'zscale', 'brightness': 0.2,
           'contrast': 1.3, 'dx': 2, 'dy': -1, 'opacity': 55}
    st = HS.LayerStack.from_legacy_background(bkg)
    (img,) = st.sky_layers()
    assert img.name == 'HST I-band' and img.extent == (-4.5, 7.5, -3.5, 5.5)
    assert (img.cmap, img.scale, img.stretch, img.brightness, img.contrast) == \
           ('viridis', 'Asinh', 'zscale', 0.2, 1.3)
    assert st.cube.opacity == pytest.approx(0.55) and (st.dx, st.dy) == (2, -1)
    assert [l.kind for l in st.layers] == ['image', 'cube']
    assert HS.LayerStack.from_legacy_background(None).sky_layers() == []


def test_hips_format_rule():
    assert HS.hips_format('CDS/P/DSS2/color') == 'jpg'
    assert HS.hips_format('cxc.harvard.edu/P/cda/hips/allsky/rgb') == 'jpg'
    assert HS.hips_format('CDS/P/HST/I') == 'fits'
    assert HS.hips_format('X', tile_format='png fits') == 'fits'
    assert HS.hips_format('X', tile_format='jpeg') == 'jpg'


def test_resample_keeps_dtype():
    rgb = np.random.default_rng(2).integers(0, 255, (10, 20, 3)).astype(np.uint8)
    out = HS.resample_to(rgb, (5, 10))
    assert out.shape == (5, 10, 3) and out.dtype == np.uint8
    assert HS.resample_to(np.ones((4, 4), np.float32), (8, 8)).shape == (8, 8)


# ── Stage 2: survey discovery, grouping, resolution, cache ──────────────────
REC_HST = {'ID': 'CDS/P/HST/I', 'obs_title': 'HST-I', 'client_category': 'Image/Optical/HST',
           'obs_regime': 'Optical', 'em_min': '6.90e-07', 'em_max': '9.829e-07',
           'hips_pixel_scale': '1.397E-5', 'hips_tile_format': 'png fits', 'hips_frame': 'equatorial'}
REC_CXC = {'ID': 'cxc.harvard.edu/P/cda/hips/allsky/rgb', 'obs_title': 'Chandra',
           'client_category': 'Image/X/Chandra', 'hips_tile_format': 'png',
           'em_min': '1.24e-10', 'em_max': '1.24e-09', 'hips_pixel_scale': '2.7e-4'}
REC_NOCAT = {'ID': 'CAMRAS/P/LABHI/Y', 'obs_title': 'LAB HI', 'obs_regime': 'HI 1.420405751768 GHz',
             'hips_tile_format': 'fits'}
REC_DENS = {'ID': 'CDS/P/SIMBAD/bib', 'obs_title': 'Simbad bib', 'client_category':
            'Ancillary/Simbad bibliography/By publication dates', 'hips_tile_format': 'png'}
REC_OUT = {'ID': 'CDS/P/Constellations', 'obs_title': 'Constellations',
           'client_category': 'Outreach/Constellations', 'hips_tile_format': 'png'}


def test_survey_tree_placement():
    s = HS.survey_from_record(REC_HST)
    assert (s.regime, s.group, s.fmt, s.is_colour) == ('Optical', 'HST', 'fits', False)
    assert s.pixscale_arcsec == pytest.approx(0.0503, abs=1e-3)
    c = HS.survey_from_record(REC_CXC)
    assert (c.regime, c.group, c.fmt, c.is_colour) == ('X-ray', 'Chandra', 'jpg', True)
    assert HS.survey_from_record(REC_NOCAT).regime == 'Radio'          # "HI … GHz" with no category
    assert HS.survey_from_record(REC_DENS).regime == 'Density maps'    # not imaging
    assert HS.survey_from_record(REC_OUT).regime == 'Outreach'
    tree = HS.group_surveys([HS.survey_from_record(r) for r in (REC_HST, REC_CXC, REC_NOCAT, REC_DENS, REC_OUT)])
    assert list(tree) == ['X-ray', 'Optical', 'Radio', 'Density maps', 'Outreach']   # Aladin's order


def test_band_labels():
    assert HS.em_label(6.9e-7, 9.829e-7) == '690–983 nm'
    assert HS.em_label(3.4e-6, 3.4e-6) == '3.4 µm'
    assert HS.em_label(1.24e-10, 1.24e-9) == '1–10 keV'
    assert HS.em_label(0.21, 0.21).endswith('GHz')
    assert HS.em_label(float('nan'), None) == ''
    assert HS.em_label(1.44e-7, 2.29e-6) == '0.144–2.29 µm'      # wide band: no e-notation
    assert 'e' not in HS.em_label(1.15e-7, 1.1e-6)


def test_native_oversample():
    assert HS.native_oversample(0.29, 0.05, (207, 525)) == pytest.approx(5.71, abs=0.01)  # HST on KCWI
    assert HS.native_oversample(0.29, 1.0, (207, 525)) == 1.0      # coarser survey: never below 1
    assert HS.native_oversample(0.7, 0.05, (200, 200)) == 8.0      # capped at 8x
    assert HS.native_oversample(0.29, 0.05, (300, 900)) == pytest.approx(3000 / 900, abs=0.01)  # 3000 px cap
    assert HS.native_oversample(0.29, float('nan'), (10, 10)) == 1.0


def test_fetch_and_discovery_are_cached(tmp_path, monkeypatch):
    monkeypatch.setenv('HYPERCUBE_SKY_CACHE', str(tmp_path))
    calls = {'fetch': 0, 'moc': 0}

    def fake_fetch(hips_id, wcs, shape, fmt):
        calls['fetch'] += 1
        return np.full(shape, 7, np.float32)
    monkeypatch.setattr(HS, '_fetch_hips_uncached', fake_fetch)

    def fake_json(url, params, timeout=60):
        calls['moc'] += 1
        return [REC_HST, REC_CXC]
    monkeypatch.setattr(HS, '_http_json', fake_json)
    w = _wcs()
    big, shape, _ = HS.field_grid(w, 40, 30)
    a = HS.fetch_hips('CDS/P/HST/I', big, shape, 'fits')
    b = HS.fetch_hips('CDS/P/HST/I', big, shape, 'fits')
    assert calls['fetch'] == 1 and np.array_equal(a, b)
    big2, shape2, _ = HS.field_grid(w, 40, 30, oversample=2)   # different grid: a new fetch
    HS.fetch_hips('CDS/P/HST/I', big2, shape2, 'fits')
    assert calls['fetch'] == 2
    s1 = HS.discover_surveys(206.1756, 55.8869, 0.01)
    s2 = HS.discover_surveys(206.1756, 55.8869, 0.01)
    assert calls['moc'] == 1 and [s.id for s in s1] == [s.id for s in s2] == [REC_HST['ID'], REC_CXC['ID']]


def test_make_survey_layer_native_grid(tmp_path, monkeypatch):
    monkeypatch.setenv('HYPERCUBE_SKY_CACHE', str(tmp_path))
    monkeypatch.setattr(HS, '_fetch_hips_uncached', lambda h, w, shape, f: np.zeros(shape, np.float32))
    from astropy.io.fits import Header
    hdr = Header(); w = _wcs(cd=False)
    hdr.update(w.to_header())
    lay = HS.make_survey_layer(hdr, 40, 30, 'CDS/P/HST/I', 'HST', fmt='fits', pixscale_arcsec=0.05)
    assert lay.source['oversample'] == 6.0                    # 0.3"/0.05"
    assert lay.data.shape == (90 * 6, 120 * 6)
    assert lay.extent == (-40.5, 79.5, -30.5, 59.5)            # same field as at cube resolution
    cube_res = HS.make_survey_layer(hdr, 40, 30, 'CDS/P/HST/I', 'HST', fmt='fits', resolution='cube')
    assert cube_res.data.shape == (90, 120) and cube_res.source['oversample'] == 1.0


def test_bc_by_clim_equals_bc_by_pixels():
    """Brightness/contrast as colour limits (instant) must show exactly what
    re-normalising the pixels would."""
    import matplotlib
    from matplotlib.colors import Normalize
    cmap = matplotlib.colormaps['magma']
    base = HS.normalize(np.random.default_rng(3).normal(size=(40, 40)), '99%', 'Asinh')
    for b, c in ((0.0, 1.0), (0.3, 1.0), (-0.4, 2.5), (0.2, 0.3), (0.0, 3.0)):
        vmin, vmax = HS.bc_clim(b, c)
        via_clim = cmap(Normalize(vmin, vmax, clip=True)(base))
        via_pix = cmap(Normalize(0, 1, clip=True)(HS.apply_bc(base, b, c)))
        assert np.allclose(via_clim, via_pix, atol=1.5 / 255), (b, c)
    assert np.allclose(HS.apply_bc(base, 0.1, 1.7),
                       HS.normalize(np.random.default_rng(3).normal(size=(40, 40)), '99%', 'Asinh', 0.1, 1.7))
