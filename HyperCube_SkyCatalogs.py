"""Sky Layers, Stage 4 — catalog sources inside the cube's field of view.

Qt-free. `discover_catalogs` lists every VizieR table covering a position (the
CDS MocServer, as Aladin does); `catalog_layer` queries one and returns a
HyperCube_Sky.CatalogLayer placed through the cube's WCS.

Each well-known catalog (PRESETS) has an ordered list of providers, tried in
turn, because any single service can be down (CDS was, 2026-11). "No provider
answered" raises; "answered, but nothing is here" raises NoSources — the two
must never look alike to the user.
"""
from __future__ import annotations

import io
import json
import re
import time
from dataclasses import dataclass, field

import numpy as np

import HyperCube_Sky as hcsky
from HyperCube_SkyArchives import _session

MAX_ROWS = 5000
# The Harvard mirror first: the CDS front end has been answering with a fallback
# page (HTTP 404) or not at all since 2026-11.
VIZIER_HOSTS = ('https://vizier.cfa.harvard.edu', 'https://vizier.cds.unistra.fr')


class NoSources(Exception):
    """The catalog answered, and has nothing in this field."""


# ── providers: each is fn(ra, dec, radius_deg) -> (DataFrame, ra_col, dec_col) ─
def _votable(content):
    """VOTable bytes -> DataFrame (None when the service sent no table at all)."""
    import warnings
    from astropy.io.votable import parse
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        tables = list(parse(io.BytesIO(content), verify='ignore').iter_tables())
        if not tables:
            return None
        t = tables[0].to_table(use_names_over_ids=True)
    t = t[[c for c in t.colnames if len(t[c].shape) == 1]]      # no array columns
    df = t.to_pandas()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = [v.decode('utf-8', 'replace') if isinstance(v, bytes)
                     else ' '.join(str(x) for x in np.ravel(v)) if isinstance(v, np.ndarray) else v
                     for v in df[c]]
    return df


def _text_columns(content):
    """VizieR declares some text columns (SimbadName, Ref…) as variable-length lists
    of numbers, which turns "Mrk 273" into [--, 273.0]. Its tables are plain text, so
    reading every such column as text is always right."""
    return re.sub(rb'(<FIELD [^>]*datatype=")(?:float|double|short|int|long|unsignedByte)("[^>]* arraysize="\*")',
                  rb'\1char\2', content)


def _error_text(content):
    """The service's own explanation, from an error VOTable or an HTML page."""
    s = content.decode('utf-8', 'replace')
    m = re.search(r'QUERY_STATUS"[^>]*value="ERROR"[^>]*>\s*([^<]{3,200})', s)
    return m.group(1).strip() if m else 'it did not return a table'


def tap(url, adql, ra_col='ra', dec_col='dec', frame='ICRS'):
    """A TAP provider. `adql` is 'columns FROM table [WHERE extra]'."""
    def run(ra, dec, r, positions_only=False):
        body, _, extra = adql.partition(' WHERE ')
        q = (f"SELECT TOP {MAX_ROWS} {body} WHERE "
             f"CONTAINS(POINT('{frame}',{ra_col},{dec_col}),CIRCLE('{frame}',{ra:.7f},{dec:.7f},{r:.7f}))=1"
             + (f' AND {extra}' if extra else ''))
        res = _session(45).post(url + '/sync', data=dict(
            REQUEST='doQuery', LANG='ADQL', FORMAT='votable', MAXREC=MAX_ROWS, QUERY=q))
        try:
            df = _votable(res.content)
        except Exception:
            df = None
        if df is None:
            raise RuntimeError(_error_text(res.content))
        return df, ra_col, dec_col
    run.label = url.split('/')[2]
    return run


def vizier(table, ra_col='_RAJ2000', dec_col='_DEJ2000', host=VIZIER_HOSTS[0]):
    """A VizieR cone search. `_RAJ2000/_DEJ2000` are computed by VizieR, so every
    table has them, in decimal degrees, whatever its own columns are."""
    def run(ra, dec, r, positions_only=False):
        params = {'-source': table, '-c': f'{ra:.7f} {dec:+.7f}', '-c.rd': f'{r:.7f}',
                  '-out.max': MAX_ROWS}
        # Counting needs positions only: '-out' replaces the table's own columns.
        params['-out' if positions_only else '-out.add'] = '_RAJ2000,_DEJ2000'
        res = _session(45).get(host + '/viz-bin/votable', params=params)
        res.raise_for_status()
        try:
            df = _votable(_text_columns(res.content))
        except Exception:
            df = None
        if df is None:
            raise RuntimeError(_error_text(res.content))
        return df, ra_col, dec_col
    run.label = host.split('/')[2]
    return run


def _viz(table, **kw):
    return [vizier(table, host=h, **kw) for h in VIZIER_HOSTS]


_IRSA = 'https://irsa.ipac.caltech.edu/TAP'
_HEASARC = 'https://heasarc.gsfc.nasa.gov/xamin/vo/tap'


# ── what can be added ────────────────────────────────────────────────────────
@dataclass
class Catalog:
    id: str
    title: str
    band: str = ''
    rows: float = float('nan')            # whole-sky row count
    popularity: float = 0.0               # VizieR's own usage score
    description: str = ''
    providers: list = field(default_factory=list)
    name_col: tuple = ()                  # candidates; the first present is the source name
    info: tuple = ()                      # columns for the hover text and the table
    color: str = '#facc15'
    marker: str = 'o'
    keep: object = None                   # optional row filter, df -> bool mask


# Gaia positions are epoch 2016 (its own RA/Dec), not VizieR's J2000-propagated
# ones, so that every Gaia provider gives the same positions.
PRESETS = [
    Catalog('simbad', 'SIMBAD', 'All', description='Named objects from the literature, with type and redshift',
            providers=[tap(f'https://{h}/simbad/sim-tap', 'main_id, otype, rvz_redshift, nbref, ra, dec FROM basic')
                       for h in ('simbad.harvard.edu', 'simbad.cds.unistra.fr')],
            name_col=('main_id',), info=('otype', 'rvz_redshift'), color='#f97316', marker='o'),
    # No squares anywhere: a square marker reads as the spaxel cursor on the cube.
    Catalog('ned', 'NED', 'All', description='Extragalactic objects, with type and redshift',
            providers=[tap('https://ned.ipac.caltech.edu/tap', '* FROM NEDTAP.objdir', frame='J2000')],
            name_col=('prefname',), info=('prefphytype', 'z'), color='#22d3ee', marker='D'),
    Catalog('gaia', 'Gaia DR3', 'Optical', description='Stars with the best positions available (epoch 2016)',
            providers=_viz('I/355/gaiadr3', ra_col='RA_ICRS', dec_col='DE_ICRS')
            + [tap('https://dc.g-vo.org/tap', '* FROM gaia.dr3lite'),
               tap('https://gea.esac.esa.int/tap-server/tap', '* FROM gaiadr3.gaia_source')],
            name_col=('Source', 'source_id', 'SOURCE_ID'),
            info=('Gmag', 'phot_g_mean_mag', 'Plx', 'parallax', 'PM'), color='#facc15', marker='*'),
    Catalog('ps1', 'Pan-STARRS DR2', 'Optical', description='Deep optical sources (grizy)',
            providers=_viz('II/389/ps1_dr2')
            + [tap('https://mast.stsci.edu/vo-tap/api/v0.1/ps1dr2',
                   'objName, raMean, decMean, nDetections, gMeanPSFMag, rMeanPSFMag, iMeanPSFMag, '
                   'zMeanPSFMag, yMeanPSFMag FROM dbo.MeanObjectView WHERE nDetections > 2',
                   'raMean', 'decMean')],
            name_col=('objID', 'objname', 'objName'), info=('rmag', 'imag', 'rmeanpsfmag', 'imeanpsfmag'),
            color='#4ade80', marker='o',
            # Single detections are mostly artefacts (hundreds around a bright galaxy).
            keep=lambda df: (df['Nd'] > 2).fillna(False).to_numpy(bool) if 'Nd' in df else slice(None)),
    Catalog('sdss', 'SDSS DR16', 'Optical', description='ugriz photometry and spectroscopic redshifts',
            providers=_viz('V/154/sdss16', ra_col='RA_ICRS', dec_col='DE_ICRS'),
            name_col=('SDSS16', 'objID'), info=('rmag', 'zsp', 'zph'), color='#a3e635', marker='o',
            keep=lambda df: (df['mode'] == 1).fillna(False).to_numpy(bool) if 'mode' in df else slice(None)),  # primary only
    Catalog('2mass', '2MASS', 'Infrared', description='J, H, K point sources',
            providers=_viz('II/246/out')
            + [tap(_IRSA, 'designation, ra, dec, j_m, h_m, k_m FROM fp_psc')],
            name_col=('2MASS', 'designation'), info=('Jmag', 'Kmag', 'j_m', 'k_m'), color='#fb7185', marker='^'),
    Catalog('allwise', 'AllWISE', 'Infrared', description='3.4–22 µm sources',
            providers=_viz('II/328/allwise')
            + [tap(_IRSA, 'designation, ra, dec, w1mpro, w2mpro, w3mpro, w4mpro FROM allwise_p3as_psd')],
            name_col=('AllWISE', 'designation'), info=('W1mag', 'W2mag', 'W3mag', 'w1mpro', 'w2mpro', 'w3mpro'),
            color='#ef4444', marker='v'),
    Catalog('galex', 'GALEX', 'UV', description='FUV / NUV sources', providers=_viz('II/335/galex_ais'),
            name_col=('Name',), info=('FUVmag', 'NUVmag'), color='#c084fc', marker='o'),
    Catalog('csc', 'Chandra CSC 2.1', 'X-ray', description='Chandra X-ray sources',
            providers=_viz('IX/70/csc21mas') + [tap(_HEASARC, '* FROM csc')],
            name_col=('2CXO', 'name'), info=('signi', 'Fluxb', 'flux_b'), color='#60a5fa', marker='P'),
    Catalog('xmm', 'XMM-Newton (4XMM+)', 'X-ray', description='XMM-Newton X-ray sources',
            providers=_viz('IX/69/xmm4d13s') + [tap(_HEASARC, '* FROM xmmssc')],
            name_col=('4XMM', 'name'), info=('Flux8', 'ep_8_flux'), color='#818cf8', marker='X'),
    Catalog('first', 'FIRST 1.4 GHz', 'Radio', description='VLA 1.4 GHz, 5″ beam',
            providers=_viz('VIII/92/first14') + [tap(_HEASARC, '* FROM first')],
            name_col=('FIRST', 'name'), info=('Fpeak', 'Fint', 'flux_20_cm', 'int_flux_20_cm'),
            color='#e879f9', marker='p'),
    Catalog('nvss', 'NVSS 1.4 GHz', 'Radio', description='VLA 1.4 GHz, 45″ beam',
            providers=_viz('VIII/65/nvss') + [tap(_HEASARC, '* FROM nvss')],
            name_col=('NVSS', 'name'), info=('S1.4', 'flux_20_cm'), color='#d946ef', marker='h'),
]
_COLOURS = ('#facc15', '#22d3ee', '#4ade80', '#f97316', '#c084fc', '#fb7185', '#60a5fa', '#a3e635')


def discover_catalogs(ra, dec, radius_deg, timeout=60, use_cache=True, max_age_days=7):
    """Every VizieR table whose coverage overlaps the circle, most used first.
    Tables replaced by a newer release are left out."""
    key = hcsky._cache_key('mocserver-cat', round(ra, 4), round(dec, 4), round(radius_deg, 4))
    path = hcsky.cache_dir() / f'catalogs_{key}.json'
    if use_cache and path.exists() and time.time() - path.stat().st_mtime < max_age_days * 86400:
        recs = json.loads(path.read_text())
    else:
        recs = hcsky._http_json(hcsky.MOCSERVER, dict(
            RA=ra, DEC=dec, SR=radius_deg, intersect='overlaps', dataproduct_type='catalog',
            fmt='json', get='record', fields='ID,obs_title,obs_regime,nb_rows,vizier_popularity,'
                                             'obs_description,obs_superseded_by'), timeout=timeout)
        path.write_text(json.dumps(recs))
    return catalogs_from_records(recs)


def catalogs_from_records(recs):
    out = []
    for r in recs:
        rid = str(r.get('ID', ''))
        # CDS/<VizieR table>, e.g. CDS/I/355/gaiadr3; others have no cone search here
        if not re.match(r'CDS/[A-Z]+/.+', rid) or r.get('obs_superseded_by'):
            continue
        table = rid[4:]
        reg = r.get('obs_regime') or ''
        title = str(hcsky._first(r.get('obs_title')) or table)
        out.append(Catalog(
            id=table, title=title, band=', '.join(reg) if isinstance(reg, list) else str(reg),
            rows=hcsky._f(r.get('nb_rows')), popularity=np.nan_to_num(hcsky._f(r.get('vizier_popularity'))),
            description=str(hcsky._first(r.get('obs_description')) or ''),
            providers=_viz(table), color=_COLOURS[sum(table.encode()) % len(_COLOURS)]))
    return sorted(out, key=lambda c: -c.popularity)


# ── query -> layer ───────────────────────────────────────────────────────────
def query(cat, ra, dec, radius_deg, positions_only=False):
    """(DataFrame, ra_col, dec_col, provider label) from the first provider that
    answers. Raises with every provider's reason when none does. `positions_only`
    asks VizieR for RA/Dec alone (TAP providers ignore it)."""
    why = []
    for p in cat.providers:
        try:
            if positions_only:
                try:
                    df, rc, dc = p(ra, dec, radius_deg, positions_only=True)
                except TypeError:            # a provider without the option
                    df, rc, dc = p(ra, dec, radius_deg)
            else:
                df, rc, dc = p(ra, dec, radius_deg)
            low = {c.lower(): c for c in df.columns}        # services disagree on case
            return df, low[rc.lower()], low[dc.lower()], p.label
        except Exception as e:
            why.append(f'{p.label}: {type(e).__name__ if "HTTPSConnectionPool" in str(e) else str(e)[:120]}')
    raise RuntimeError('no service answered (' + '; '.join(why) + ')')


_SKIP = re.compile(r'^_|^e_|^f_|^(ra|de)|recno|objid|^[lb]ii$|htm|uid|seq', re.I)


def field_cone(header, nx, ny, wide=False):
    """(ra, dec, radius_deg, bx, by): the cone enclosing the cube's field and
    the pixel box a source must fall in. wide=False is the cube's own field
    (plus one pixel); True is the 3x field the image layers cover."""
    w = hcsky.cube_celestial_wcs(header, nx, ny)
    px, py = (nx + 1, ny + 1) if wide else (1, 1)
    bx, by = (-0.5 - px, nx - 0.5 + px), (-0.5 - py, ny - 0.5 + py)
    c = w.pixel_to_world((nx - 1) / 2, (ny - 1) / 2).icrs
    r = float(np.max(c.separation(w.pixel_to_world([bx[0], bx[0], bx[1], bx[1]],
                                                   [by[0], by[1], by[0], by[1]])).deg))
    return float(c.ra.deg), float(c.dec.deg), r, bx, by


def _in_field(cat, header, nx, ny, wide, positions_only=False):
    """Query and cut to the field: (df, ra, dec, x, y, inside, rc, dc, via, truncated)."""
    ra0, dec0, r, bx, by = field_cone(header, nx, ny, wide)
    df, rc, dc, via = query(cat, ra0, dec0, r, positions_only=positions_only)
    truncated = len(df) >= MAX_ROWS
    df = df[np.isfinite(df[rc].astype(float)) & np.isfinite(df[dc].astype(float))]
    if cat.keep is not None and len(df):
        df = df[cat.keep(df)]
    ra, dec = df[rc].to_numpy(float), df[dc].to_numpy(float)
    x, y = hcsky.sky_to_cube(header, nx, ny, ra, dec) if len(df) else (np.zeros(0), np.zeros(0))
    inside = (x > bx[0]) & (x < bx[1]) & (y > by[0]) & (y < by[1])
    return df, ra, dec, x, y, inside, rc, dc, via, truncated


def count_in_field(cat, header, nx, ny, wide=False):
    """(n sources inside the cube's field, truncated?, provider label).

    The same cone and pixel box as `catalog_layer`, so the number is what
    adding the catalog would draw. A catalog with a row filter (`keep`) needs
    its columns, so it is queried in full; any other table fetches positions
    only, which keeps counting hundreds of VizieR tables affordable.
    """
    _df, _ra, _dec, _x, _y, inside, _rc, _dc, via, truncated = _in_field(
        cat, header, nx, ny, wide, positions_only=cat.keep is None)
    return int(np.count_nonzero(inside)), bool(truncated), via


def field_key(header, nx, ny, wide=False):
    """Cache key for counts in this field (the cone, the box and `wide`)."""
    ra0, dec0, r, _bx, _by = field_cone(header, nx, ny, wide)
    return hcsky._cache_key('field-counts', round(ra0, 5), round(dec0, 5), round(r, 6),
                            int(nx), int(ny), bool(wide))


def load_counts(key, max_age_days=7):
    """{catalog id: [n, truncated]} counted earlier for this field, or {}."""
    path = hcsky.cache_dir() / f'counts_{key}.json'
    try:
        if time.time() - path.stat().st_mtime < max_age_days * 86400:
            return json.loads(path.read_text())
    except Exception:
        pass
    return {}


def save_counts(key, counts):
    try:
        (hcsky.cache_dir() / f'counts_{key}.json').write_text(json.dumps(counts))
    except Exception:
        pass


def catalog_layer(cat, header, nx, ny, wide=False):
    """Query `cat` around the cube and return a CatalogLayer. wide=False keeps
    sources inside the cube's own field (plus one pixel); True keeps the 3x field
    the image layers cover."""
    df, ra, dec, x, y, inside, rc, dc, via, truncated = _in_field(cat, header, nx, ny, wide)
    if not inside.any():
        raise NoSources(f'no sources in {"this field" if wide else "the cube field"}, according to {via}')
    df = df[inside].reset_index(drop=True)
    cols = list(df.columns)
    name_col = next((n for n in cat.name_col if n in cols), None)
    info = [n for n in cat.info if n in cols]
    if not cat.info:                      # a generic table: its first real columns
        useful = [n for n in cols if n not in (rc, dc) and not _SKIP.search(n) and df[n].notna().any()]
        name_col = name_col or next((n for n in useful if df[n].dtype == object), None)
        info = [n for n in useful if n != name_col][:4]
    return hcsky.CatalogLayer(
        name=cat.title, table=df, ra=ra[inside], dec=dec[inside], x=x[inside], y=y[inside],
        name_col=name_col, info=info, color=cat.color, marker=cat.marker,
        source={'kind': 'catalog', 'id': cat.id, 'via': via, 'wide': wide, 'truncated': truncated})
