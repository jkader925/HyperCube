"""Catalog layers (HyperCube_SkyCatalogs + the stack rules in HyperCube_Sky). Offline."""
import pickle

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

import HyperCube_Sky as HS
import HyperCube_SkyArchives as HA
import HyperCube_SkyCatalogs as HC

NX, NY = 40, 30


def header():
    h = fits.Header()
    h.update(CTYPE1='RA---TAN', CTYPE2='DEC--TAN', CRVAL1=150.0, CRVAL2=30.0, CRPIX1=20.5, CRPIX2=15.5,
             CDELT1=-0.3 / 3600, CDELT2=0.3 / 3600, CUNIT1='deg', CUNIT2='deg', RADESYS='ICRS')
    return h


def sources(x, y):
    from astropy.wcs import WCS
    ra, dec = WCS(header()).all_pix2world(x, y, 0)
    return pd.DataFrame({'ID': [f's{i}' for i in range(len(x))], 'ra': ra, 'dec': dec,
                         'z': pd.array([0.1] + [pd.NA] * (len(x) - 1), dtype='Float64')})


def provider(result, label='fake'):
    def run(ra, dec, r):
        if isinstance(result, Exception):
            raise result
        return result, 'RA', 'DEC'          # services disagree on column case
    run.label = label
    return run


def cat(*providers):
    return HC.Catalog('t', 'Test', providers=list(providers), name_col=('ID',), info=('z',))


X, Y = np.array([3.0, 20.0, 38.5, -20.0, 200.0]), np.array([4.0, 15.25, 28.0, 10.0, 10.0])


def test_positions_and_field():
    c = cat(provider(sources(X, Y)))
    l = HC.catalog_layer(c, header(), NX, NY)
    assert np.allclose(l.x, X[:3], atol=1e-4) and np.allclose(l.y, Y[:3], atol=1e-4)
    assert len(HC.catalog_layer(c, header(), NX, NY, wide=True)) == 4
    assert l.summary(0) == 's0\nz: 0.1' and l.summary(1) == 's1'     # a missing value is left out


def test_next_provider_is_tried_and_failure_is_not_empty():
    good = provider(sources(X, Y), 'good')
    assert HC.catalog_layer(cat(provider(RuntimeError('down')), good), header(), NX, NY).source['via'] == 'good'
    with pytest.raises(RuntimeError, match='down'):
        HC.catalog_layer(cat(provider(RuntimeError('down'))), header(), NX, NY)
    for empty in (sources(X, Y).iloc[:0], sources(X[4:], Y[4:])):
        with pytest.raises(HC.NoSources):
            HC.catalog_layer(cat(provider(empty)), header(), NX, NY)


def test_stack_order_shift_and_session():
    st, l = HS.LayerStack(), HC.catalog_layer(cat(provider(sources(X, Y))), header(), NX, NY)
    st.add(l, 'top')
    im = st.add(HS.ImageLayer('im', np.zeros((4, 4), np.float32), (0, 1, 0, 1), dx=1.25), 'top')
    assert [k.kind for k in st.layers] == ['cube', 'image', 'catalog']
    st.move(im.id, +1)
    assert st.layers[-1] is l
    x = l.x.copy()
    st.shift_extents(2, 0)
    assert np.allclose(l.x, x + 2)
    h = header()
    h['CRPIX1'] += 2                    # what "Write to cube WCS" does to the header
    l.locate(h, NX, NY)
    assert np.allclose(l.x, x + 2, atol=1e-4)
    back = HS.LayerStack.from_session(pickle.loads(pickle.dumps(st.to_session())))
    assert back.get(im.id).dx == 1.25 and back.get(l.id).table.equals(l.table)


def test_table_list():
    recs = [{'ID': 'CDS/I/355/gaiadr3', 'obs_title': 'Gaia', 'vizier_popularity': '9', 'obs_regime': ['Optical', 'Radio']},
            {'ID': 'CDS/II/1/x', 'obs_title': 'Top', 'vizier_popularity': '50'},
            {'ID': 'CDS/IX/44/old', 'obs_superseded_by': 'IX/46'}, {'ID': 'JAXA/AKARI/x'}]
    got = HC.catalogs_from_records(recs)
    assert [(c.id, c.band) for c in got] == [('II/1/x', ''), ('I/355/gaiadr3', 'Optical, Radio')]


def test_network_error_never_starts_a_whole_file_download(monkeypatch):
    import requests
    monkeypatch.setattr(HA, 'download', lambda *a, **k: pytest.fail('downloaded the whole file'))
    monkeypatch.setattr(HA.time, 'sleep', lambda s: None)
    img = HA.ArchiveImage('T', 'HST', 'ACS', 'F1', 'http://x/big.fits', 'range')

    def drop(*a, **k):
        raise requests.ConnectionError('dropped')
    monkeypatch.setattr(HA, 'HttpRangeFile', drop)
    with pytest.raises(requests.ConnectionError):
        HA.archive_layer(img, header(), NX, NY)

    def whole(*a, **k):
        e = HA.NotPartial('no ranges')
        e.size = 400e6
        raise e
    monkeypatch.setattr(HA, 'HttpRangeFile', whole)
    with pytest.raises(RuntimeError, match='400 MB'):
        HA.archive_layer(img, header(), NX, NY)


def test_array_cells_do_not_break_the_table():
    df = sources(X, Y)
    df['list'] = [np.array([1.0, 2.0])] + [np.array([])] * 4
    l = HC.catalog_layer(HC.Catalog('t', 'T', providers=[provider(df)], name_col=('ID',), info=('list',)),
                         header(), NX, NY)
    assert l.summary(0).startswith('s0\nlist: [') and l.summary(1) == 's1'
    assert not HS.blank(np.ma.masked_array([1, 2], [True, False])) and HS.blank(pd.NA) and HS.blank(None)


def test_vizier_text_column_declared_as_numbers():
    vot = b"""<VOTABLE version="1.4"><RESOURCE><TABLE>
    <FIELD name="SimbadName" ucd="meta.id" datatype="float" arraysize="*"></FIELD>
    <FIELD name="z" datatype="float"></FIELD>
    <DATA><TABLEDATA><TR><TD>Mrk 273</TD><TD>0.0378</TD></TR></TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>"""
    df = HC._votable(HC._text_columns(vot))
    assert df['SimbadName'][0] == 'Mrk 273' and abs(df['z'][0] - 0.0378) < 1e-6
    assert isinstance(HC._votable(vot)['SimbadName'][0], str)      # a real list is flattened to text


def test_drag_reorder():
    st = HS.LayerStack()
    im = [HS.ImageLayer(n, np.zeros((2, 2), np.float32), (0, 1, 0, 1)) for n in 'abc']
    for l in im:
        st.add(l, 'top')
    shown = lambda: ''.join('#' if l.kind == 'cube' else l.name for l in st.layers[::-1])
    assert shown() == 'cba#'
    for who, gap, want in ((im[2], 4, 'ba#c'), (im[2], 0, 'cba#'), (im[1], 1, 'cba#'), (im[1], 2, 'cba#'), (im[0], 1, 'cab#')):
        st.move_to(who.id, gap)
        assert shown() == want
