"""Target coordinates from a cube header, and NED resolution by position (Qt-free).

Why this exists: "Resolve coordinates" used to query NED at CRVAL1/CRVAL2 — the
WCS reference pixel, which is usually the MAP CENTRE, not the target. On a
Spitzer IRS map of V838 Mon's light echo the two are 1.6' apart, outside the
0.5' search radius. Headers state the target in many dialects (JWST TARG_RA,
HST RA_TARG, KCWI TARGRA, Spitzer RA_REF, …), sometimes in degrees and
sometimes sexagesimal, so this module gathers every pair it recognises, ranks
target keywords above pointing and WCS ones, and says when it is not sure.
"""
from __future__ import annotations

import math
import re
import warnings

import numpy as np

# (RA key, Dec key, kind, description), in priority order. 'target' keywords
# name the science target; 'pointing' ones where the telescope/aperture was
# commanded (offset from the target for maps and dithers); 'wcs' is the WCS
# reference pixel. Only a 'target' pair makes the choice "sure".
KNOWN_PAIRS = (
    ('TARG_RA', 'TARG_DEC', 'target', 'target (JWST)'),
    ('RA_TARG', 'DEC_TARG', 'target', 'target (HST)'),
    ('TARGRA', 'TARGDEC', 'target', 'target (KCWI / Keck)'),
    ('OBJRA', 'OBJDEC', 'target', 'object'),
    ('RA_OBJ', 'DEC_OBJ', 'target', 'object'),
    ('OBJ_RA', 'OBJ_DEC', 'target', 'object'),
    ('TARG_RA0', 'TARG_DEC0', 'target', 'target'),
    ('RA_REF', 'DEC_REF', 'pointing', 'commanded reference position'),
    ('RA_RQST', 'DEC_RQST', 'pointing', 'requested pointing'),
    ('RA', 'DEC', 'pointing', 'telescope pointing'),
    ('OBSRA', 'OBSDEC', 'pointing', 'telescope pointing'),
    ('RA_SLT', 'DEC_SLT', 'pointing', 'slit centre'),
    ('RA_FOV', 'DEC_FOV', 'pointing', 'field-of-view centre'),
    ('CRVAL1', 'CRVAL2', 'wcs', 'WCS reference pixel'),
)

AGREE_ARCSEC = 3.0   # two pairs closer than this name the same position


def _looks_sexagesimal(s):
    return bool(re.search(r'[:hdms°\'"]|\d\s+\d', s.strip()))


def parse_ra(value):
    """RA in degrees from a header value or typed text, or None.

    Numbers are degrees; sexagesimal strings ('07:03:55.4', '07h03m55.4s',
    '07 03 55.4') are hours.
    """
    if value is None:
        return None
    if isinstance(value, (int, float, np.floating)) and not isinstance(value, bool):
        v = float(value)
        return v % 360.0 if math.isfinite(v) else None
    s = str(value).strip()
    if not s:
        return None
    try:
        if not _looks_sexagesimal(s):
            v = float(s)
            return v % 360.0 if math.isfinite(v) else None
        from astropy.coordinates import Angle
        import astropy.units as u
        return float(Angle(s, unit=u.hourangle).degree) % 360.0
    except Exception:
        return None


def parse_dec(value):
    """Dec in degrees from a header value or typed text, or None."""
    if value is None:
        return None
    if isinstance(value, (int, float, np.floating)) and not isinstance(value, bool):
        v = float(value)
        return v if math.isfinite(v) and abs(v) <= 90 else None
    s = str(value).strip()
    if not s:
        return None
    try:
        if not _looks_sexagesimal(s):
            v = float(s)
        else:
            from astropy.coordinates import Angle
            import astropy.units as u
            v = float(Angle(s, unit=u.deg).degree)
        return v if math.isfinite(v) and abs(v) <= 90 else None
    except Exception:
        return None


def separation_arcsec(ra1, dec1, ra2, dec2):
    """Great-circle separation (haversine), arcsec."""
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    a = (math.sin((d2 - d1) / 2) ** 2
         + math.cos(d1) * math.cos(d2) * math.sin((r2 - r1) / 2) ** 2)
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(a)))) * 3600.0


def format_sexagesimal(ra, dec):
    """('07:03:57.71', '-03:57:47.3')."""
    from astropy.coordinates import Angle
    import astropy.units as u
    return (Angle(ra, u.deg).to_string(unit=u.hourangle, sep=':', precision=2, pad=True),
            Angle(dec, u.deg).to_string(unit=u.deg, sep=':', precision=1,
                                        alwayssign=True, pad=True))


def _comment(header, key):
    try:
        return str(header.comments[key]).strip()
    except Exception:
        return ''


def _is_celestial_wcs(header):
    c1 = str(header.get('CTYPE1', '')).upper()
    c2 = str(header.get('CTYPE2', '')).upper()
    return c1.startswith('RA') and c2.startswith('DEC')


def pair_from_keys(header, ra_key, dec_key, kind='custom', desc='chosen keywords'):
    """One candidate from two named keywords, or None if they do not parse."""
    if ra_key not in header or dec_key not in header:
        return None
    if ra_key == 'CRVAL1' and not _is_celestial_wcs(header):
        return None
    ra, dec = parse_ra(header.get(ra_key)), parse_dec(header.get(dec_key))
    if ra is None or dec is None:
        return None
    return {'ra': ra, 'dec': dec, 'ra_key': ra_key, 'dec_key': dec_key,
            'kind': kind, 'desc': desc,
            'comment': _comment(header, ra_key),
            'raw': (str(header.get(ra_key)).strip(), str(header.get(dec_key)).strip())}


def field_centre(header, shape=None):
    """RA/Dec of the cube's central spaxel from its celestial WCS, or None."""
    if not _is_celestial_wcs(header):
        return None
    try:
        from astropy.wcs import WCS
        nx = int(shape[-1]) if shape is not None else int(header.get('NAXIS1', 0))
        ny = int(shape[-2]) if shape is not None else int(header.get('NAXIS2', 0))
        if nx <= 0 or ny <= 0:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            w = WCS(header).celestial
            ra, dec = w.all_pix2world([[(nx - 1) / 2.0, (ny - 1) / 2.0]], 0)[0]
        if not (math.isfinite(ra) and math.isfinite(dec)):
            return None
        return {'ra': float(ra) % 360.0, 'dec': float(dec), 'ra_key': '', 'dec_key': '',
                'kind': 'centre', 'desc': 'field centre (from the WCS)',
                'comment': f'central spaxel ({(nx - 1) / 2:g}, {(ny - 1) / 2:g})', 'raw': ('', '')}
    except Exception:
        return None


def header_candidates(header, shape=None):
    """Every position the header states, best first. List of dicts."""
    out = []
    if header is None:
        return out
    for ra_key, dec_key, kind, desc in KNOWN_PAIRS:
        c = pair_from_keys(header, ra_key, dec_key, kind, desc)
        if c is not None:
            out.append(c)
    c = field_centre(header, shape)
    if c is not None:
        out.append(c)
    return out


def choose(candidates):
    """(best candidate or None, sure: bool, note: str).

    Sure only when a TARGET keyword exists and every other target keyword
    agrees with it. Otherwise the best available pair is offered with a note
    saying why the user should check it.
    """
    if not candidates:
        return None, False, 'No coordinates found in the header - type them or choose a header field.'
    best = candidates[0]
    targets = [c for c in candidates if c['kind'] == 'target']
    others = [c for c in candidates[1:] if c['kind'] != 'centre']
    spread = max((separation_arcsec(best['ra'], best['dec'], c['ra'], c['dec'])
                  for c in others), default=0.0)
    if targets:
        bad = [c for c in targets[1:]
               if separation_arcsec(best['ra'], best['dec'], c['ra'], c['dec']) > AGREE_ARCSEC]
        if not bad:
            return best, True, ''
        return best, False, (f"Target keywords disagree: {best['ra_key']} vs "
                             f"{bad[0]['ra_key']} differ by "
                             f"{separation_arcsec(best['ra'], best['dec'], bad[0]['ra'], bad[0]['dec']):.0f}\". "
                             f"Check which is the target.")
    label = f"{best['ra_key']}/{best['dec_key']}" if best['ra_key'] else best['desc']
    note = f"No target keyword in this header - using {label} ({best['desc']})."
    if spread > AGREE_ARCSEC:
        note += f" Other header positions differ by up to {spread:.0f}\"."
    return best, False, note


# ── NED ──────────────────────────────────────────────────────────────────────

def nearest_with_redshift(rows):
    """Pick from [{'name', 'z' (float|None), 'sep_arcsec'}]: nearest WITH a z.

    Returns (row_with_z or None, nearest_row or None).
    """
    rows = [r for r in rows if r.get('sep_arcsec') is not None]
    rows.sort(key=lambda r: r['sep_arcsec'])
    with_z = [r for r in rows if r.get('z') is not None and math.isfinite(r['z'])]
    return (with_z[0] if with_z else None), (rows[0] if rows else None)


def _float_or_none(v):
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def host_name(ned_name):
    """Host of a NED sub-object: 'NGC 3938:[HK83] 116' -> 'NGC 3938', else None.

    NED names H II regions, clusters and knots inside a galaxy as
    '<host>:<catalogue> <id>'; those rarely carry a redshift of their own.
    """
    name = str(ned_name or '')
    if ':' not in name:
        return None
    host = name.split(':', 1)[0].strip()
    return host or None


def ned_object_redshift(name, timeout=15):
    """(NED preferred name, z or None) for an object name.

    Uses NED's JSON ObjectLookup service: astroquery's `Ned.query_object`
    goes through an endpoint that returned unparseable XML (2026-12-08)
    while this one kept working. astroquery is the fallback.
    """
    import json
    import urllib.request
    try:
        req = urllib.request.Request(
            'https://ned.ipac.caltech.edu/srs/ObjectLookup',
            data=json.dumps({'name': {'v': str(name)}}).encode(),
            headers={'Content-Type': 'application/json', 'User-Agent': 'HyperCube/1.0'})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read().decode('utf-8', errors='replace'))
        pref = d.get('Preferred') or {}
        if pref:
            z = _float_or_none((pref.get('Redshift') or {}).get('Value'))
            return str(pref.get('Name') or name).strip(), z
    except Exception:
        pass
    from astroquery.ipac.ned import Ned
    t = Ned.query_object(name)
    z = t['Redshift'][0]
    z = None if np.ma.is_masked(z) else _float_or_none(z)
    return str(t['Object Name'][0]).strip(), z


def ned_region(ra, dec, radius_arcmin=0.5, timeout=15):
    """NED objects within `radius_arcmin`: [{'name', 'z', 'sep_arcsec', 'type'}]."""
    try:
        from astroquery.ipac.ned import Ned
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        t = Ned.query_region(SkyCoord(ra=ra, dec=dec, unit='deg'),
                             radius=radius_arcmin * u.arcmin)
        rows = []
        for r in t:
            z = r['Redshift']
            z = None if np.ma.is_masked(z) else _float_or_none(z)
            ora, odec = _float_or_none(r['RA']), _float_or_none(r['DEC'])
            sep = (separation_arcsec(ra, dec, ora, odec) if ora is not None and odec is not None
                   else (_float_or_none(r['Separation']) or 0.0) * 60.0)
            rows.append({'name': str(r['Object Name']).strip(), 'z': z,
                         'sep_arcsec': sep, 'type': str(r['Type']).strip()})
        return rows
    except ImportError:
        pass
    import urllib.request
    url = ('https://ned.ipac.caltech.edu/cgi-bin/nph-objsearch'
           f'?search_type=Near+Position+Search&ra={ra}&dec={dec}'
           f'&radius={radius_arcmin}&of=ascii_tab&list_limit=200&img_stamp=false'
           '&zv_breaker=30000&out_csys=Equatorial&out_equinox=J2000.0')
    req = urllib.request.Request(url, headers={'User-Agent': 'HyperCube/1.0'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        text = r.read().decode('utf-8', errors='replace')
    lines = [l for l in text.splitlines() if l and not l.startswith('#')]
    if len(lines) < 2:
        return []
    head = [h.strip() for h in lines[0].split('\t')]
    rows = []
    for line in lines[1:]:
        d = dict(zip(head, line.split('\t')))
        ora = _float_or_none(d.get('RA(deg)', d.get('RA')))
        odec = _float_or_none(d.get('DEC(deg)', d.get('DEC')))
        sep = (separation_arcsec(ra, dec, ora, odec) if ora is not None and odec is not None
               else (_float_or_none(d.get('Distance (arcmin)')) or 0.0) * 60.0)
        rows.append({'name': d.get('Object Name', '').strip(),
                     'z': _float_or_none(d.get('Redshift', '').strip()),
                     'sep_arcsec': sep, 'type': d.get('Type', '').strip()})
    return rows
