"""Stage 0 probe for Sky Layers (HyperCube_Sky_SPEC.md).

Queries every service the plan depends on at one public target and reports, for
each: whether it answers, how long it takes, how many results, and which of the
columns the plan needs it actually serves. Read-only; nothing is downloaded
beyond small query responses and one small HiPS cutout.

    python sky_probe.py [RA DEC RADIUS_DEG]      (default: Mrk 273, 36")
"""
import json
import sys
import time
import urllib.parse
import urllib.request

RA, DEC, SR = (float(a) for a in sys.argv[1:4]) if len(sys.argv) > 3 else (206.1756, 55.8869, 0.01)
UA = {"User-Agent": "HyperCube-sky-probe"}
RESULTS = []

# Columns the archive adapters need (ObsCore names).
OBSCORE_COLS = ["obs_collection", "instrument_name", "dataproduct_type", "calib_level",
                "access_url", "access_format", "access_estsize", "em_min", "em_max",
                "s_resolution", "s_pixel_scale", "t_exptime", "t_min", "obs_id", "target_name"]


def run(name, fn):
    t = time.perf_counter()
    try:
        info = fn()
        status = "ok"
    except Exception as e:  # report and carry on: one dead service must not stop the probe
        info, status = f"{type(e).__name__}: {str(e)[:160]}", "FAIL"
    dt = time.perf_counter() - t
    RESULTS.append((name, status, dt, info))
    print(f"[{status:4s}] {name:34s} {dt:6.1f}s  {info}", flush=True)


def get_json(url, **params):
    req = urllib.request.Request(url + "?" + urllib.parse.urlencode(params), headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


# ── discovery ────────────────────────────────────────────────────────────────
def mocserver(kind):
    def f():
        rows = get_json("https://alasky.cds.unistra.fr/MocServer/query", RA=RA, DEC=DEC, SR=SR,
                        intersect="overlaps", dataproduct_type=kind, fmt="json", get="record",
                        fields="ID,obs_title,obs_regime,em_min,em_max,hips_order,hips_tile_format,"
                               "client_category,moc_sky_fraction")
        with_em = sum(1 for r in rows if r.get("em_min"))
        with_cat = sum(1 for r in rows if r.get("client_category"))
        return f"{len(rows)} {kind}s; em_min on {with_em}, client_category on {with_cat}"
    return f


# ── HiPS cutout ──────────────────────────────────────────────────────────────
def hips2fits(hips, fmt):
    def f():
        from astropy.wcs import WCS
        from astroquery.hips2fits import hips2fits as h2f
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [RA, DEC]
        w.wcs.crpix = [100.5, 100.5]
        w.wcs.cdelt = [-0.05 / 3600, 0.05 / 3600]       # HST-like 0.05"/px
        w.pixel_shape = (200, 200)
        res = h2f.query_with_wcs(hips=hips, wcs=w, format=fmt, min_cut=0.5, max_cut=99.5)
        import numpy as np
        arr = np.asarray(res[0].data if fmt == "fits" else res)
        return f"shape {arr.shape} dtype {arr.dtype} finite-range [{np.nanmin(arr):.3g}, {np.nanmax(arr):.3g}]"
    return f


# ── catalogs ─────────────────────────────────────────────────────────────────
def vizier(table):
    def f():
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        from astroquery.vizier import Vizier
        v = Vizier(columns=["*"], row_limit=5000)
        res = v.query_region(SkyCoord(RA, DEC, unit="deg"), radius=SR * u.deg, catalog=table)
        n = len(res[0]) if len(res) else 0
        cols = list(res[0].colnames)[:8] if len(res) else []
        return f"{n} rows; cols {cols}"
    return f


def simbad():
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.simbad import Simbad
    s = Simbad()
    s.add_votable_fields("otype", "rvz_redshift")
    res = s.query_region(SkyCoord(RA, DEC, unit="deg"), radius=SR * u.deg)
    return f"{0 if res is None else len(res)} rows; cols {list(res.colnames)[:8] if res is not None else []}"


def ned():
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from astroquery.ipac.ned import Ned
    res = Ned.query_region(SkyCoord(RA, DEC, unit="deg"), radius=SR * u.deg)
    return f"{len(res)} rows; cols {list(res.colnames)[:8]}"


# ── archives (ObsCore over TAP) ──────────────────────────────────────────────
def obscore_tap(url, table="ivoa.obscore"):
    def f():
        import pyvo
        svc = pyvo.dal.TAPService(url)
        # Which ObsCore columns does it serve?
        cols = svc.run_sync(f"SELECT TOP 1 * FROM {table}").to_table().colnames
        have = [c for c in OBSCORE_COLS if c in cols]
        miss = [c for c in OBSCORE_COLS if c not in cols]
        q = (f"SELECT TOP 2000 obs_collection, instrument_name, calib_level, access_format, "
             f"access_estsize FROM {table} WHERE dataproduct_type = 'image' AND "
             f"CONTAINS(POINT('ICRS', s_ra, s_dec), CIRCLE('ICRS', {RA}, {DEC}, {max(SR, 0.05)})) = 1")
        t = svc.run_sync(q).to_table()
        import collections
        colls = collections.Counter(str(c) for c in t["obs_collection"]).most_common(6)
        fmts = collections.Counter(str(c) for c in t["access_format"]).most_common(3)
        return (f"{len(t)} image rows (≤3′ of target); collections {colls}; formats {fmts}; "
                f"missing cols {miss}")
    return f


def sia2(url):
    def f():
        import pyvo
        res = pyvo.dal.SIA2Service(url).search(pos=(RA, DEC, max(SR, 0.05)), maxrec=500)
        t = res.to_table()
        import collections
        colls = collections.Counter(str(c) for c in t["obs_collection"]).most_common(6) if "obs_collection" in t.colnames else "?"
        return f"{len(t)} rows; collections {colls}"
    return f


if __name__ == "__main__":
    print(f"target RA {RA} Dec {DEC} radius {SR} deg\n")
    run("MocServer images", mocserver("image"))
    run("MocServer catalogs", mocserver("catalog"))
    run("hips2fits HST I (FITS)", hips2fits("CDS/P/HST/I", "fits"))
    run("hips2fits DSS2 colour (jpg/RGB)", hips2fits("CDS/P/DSS2/color", "jpg"))
    run("hips2fits Chandra RGB (jpg)", hips2fits("cxc.harvard.edu/P/cda/hips/allsky/rgb", "jpg"))
    run("VizieR Gaia DR3", vizier("I/355/gaiadr3"))
    run("VizieR AllWISE", vizier("II/328/allwise"))
    run("SIMBAD region", simbad)
    run("NED region", ned)
    run("MAST ObsCore TAP (CAOM)", obscore_tap("https://mast.stsci.edu/vo-tap/api/v0.1/caom"))
    run("ESO ObsCore TAP", obscore_tap("http://archive.eso.org/tap_obs", "ivoa.ObsCore"))
    run("IRSA ObsCore TAP", obscore_tap("https://irsa.ipac.caltech.edu/TAP"))
    run("IRSA SIA2", sia2("https://irsa.ipac.caltech.edu/SIA"))
    run("HEASARC ObsCore TAP", obscore_tap("https://heasarc.gsfc.nasa.gov/xamin/vo/tap"))
    print("\nsummary:")
    for name, status, dt, _ in RESULTS:
        print(f"  {status:4s} {dt:6.1f}s  {name}")
