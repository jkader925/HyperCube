"""Qt-free hand-off from a HyperCube cube fit to agnpipe (kcwi_outflow).

`build_config` turns what HyperCube knows after a fit — the fit CSV, the cube,
z, R, the continuum model — into an agnpipe run config. It starts from
agnpipe's own `config.yaml`, so agnpipe's physical assumptions (extinction
law, T_e, quality cuts, segmentation) stay agnpipe's; only source-specific
values are filled in:

* source: name, CSV, z, resolving power;
* geometry: nucleus (white-light peak), inclination, PA, and an optional
  kpc/spaxel override for cubes whose scale is not cosmological;
* dynamics: the stellar-continuum region agnpipe should read (reddest
  stellar region), or `rot_method: none` when the fit has no stellar LOSVD.

For CiK mock cubes (INSTRUME = CIK-MOCK, with the generator's config.json
beside the cube) the true nucleus, disk inclination/PA and kpc/spaxel are
read from the generator, and kinemetry is pinned to that geometry.

Coordinates: agnpipe uses HyperCube's 0-based spaxel indices (x = column,
y = row) and measures PA counter-clockwise from +x. Sky PAs (north through
east) convert as PA_x = 90° − PA_NE when +x is east and +y north.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parent
AGNPIPE_TEMPLATE = ROOT/"agnpipe"/"config.yaml"
MOCK_INSTRUMENT = "CIK-MOCK"


class AGNPipeHandoffError(ValueError):
    """The fit cannot be handed to agnpipe as it stands (reason in the message)."""


# ── checks on the fit ─────────────────────────────────────────────────────
def multi_component_lines(df_lines, tol_A: float = 1.0) -> list[str]:
    """Line names sharing a rest wavelength with another line in the model.

    agnpipe reads ONE component per line (it matches lines by name substring
    and keeps component 0), so a core+wing model would be read ambiguously.
    """
    if df_lines is None or len(df_lines) == 0 or "Rest Wavelength" not in df_lines:
        return []
    rest = np.asarray(df_lines["Rest Wavelength"], dtype=float)
    names = [str(n) for n in df_lines["Line_Name"]]
    out = []
    for i, w in enumerate(rest):
        if np.isfinite(w) and np.sum(np.abs(rest - w) < tol_A) > 1:
            out.append(names[i])
    return out


def stellar_region_index(df_cont) -> int | None:
    """0-based index (CSV `cont_region{i+1}_*`) of the reddest stellar region, or None."""
    if df_cont is None or len(df_cont) == 0 or "cont_type" not in df_cont:
        return None
    types = [str(t).strip().lower() for t in df_cont["cont_type"]]
    ends = np.asarray(df_cont["x2"], dtype=float) if "x2" in df_cont else np.arange(len(types), dtype=float)
    stellar = [i for i, t in enumerate(types) if t == "stellar"]
    return max(stellar, key=lambda i: ends[i]) if stellar else None


def nucleus_from_cube(cube: np.ndarray, smooth_pix: float = 1.0) -> tuple[float, float]:
    """(x, y) of the white-light peak: median over wavelength (robust to lines), lightly smoothed."""
    from scipy.ndimage import gaussian_filter
    white = np.nanmedian(np.asarray(cube, dtype=float), axis=0)
    white = np.where(np.isfinite(white), white, 0.)
    if smooth_pix > 0: white = gaussian_filter(white, smooth_pix)
    y, x = np.unravel_index(int(np.argmax(white)), white.shape)
    return float(x), float(y)


# ── CiK mock cubes ─────────────────────────────────────────────────────────
def _rx(a): c, s = np.cos(a), np.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def _rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def disk_geometry_from_normal(normal: np.ndarray) -> tuple[float, float]:
    """(inclination°, major-axis PA° CCW from +x east) of a disk with this sky-frame normal."""
    n = np.asarray(normal, dtype=float); n = n/np.linalg.norm(n)
    inc = float(np.degrees(np.arccos(min(abs(n[2]), 1.0))))
    pa = float(np.degrees(np.arctan2(n[0], -n[1])) % 180.0)  # line of nodes ẑ × n̂
    return inc, pa


def mock_geometry(cube_path: str | Path) -> dict | None:
    """True nucleus / disk geometry / scale of a CiK mock cube, or None if not a mock.

    Isolated galaxy: nucleus at the field centre, disk normal from (inclination,
    PA). Merger: galaxy 1 (the outflow host) — its nucleus from scene.npz and
    its spin from the encounter's rotations.
    """
    cube_path = Path(cube_path)
    d = cube_path.parent
    cfg_path = d/"config.json"
    if not cfg_path.exists(): return None
    try:
        from astropy.io import fits
        h = fits.getheader(cube_path)
    except Exception:
        return None
    if str(h.get("INSTRUME", "")).strip() != MOCK_INSTRUMENT: return None
    cfg = json.loads(cfg_path.read_text())
    o, s, m = cfg["observation"], cfg["scene"], cfg.get("merger", {})
    npix = int(o["npix"])
    kpp = float(h.get("KPCPIX", o["fov_kpc"]/npix))
    centre = (npix - 1)/2
    if m.get("enabled"):
        a = np.deg2rad
        view = _rz(a(90 - m["view_pa_deg"])) @ _rx(a(m["view_inclination_deg"]))
        spin = _rz(a(m["spin_arg1_deg"])) @ _rx(a(m["spin_incl1_deg"]))
        normal = view @ spin @ np.array([0., 0., 1.])
        nuc_kpc = np.zeros(2)
        scene = d/"scene.npz"
        if scene.exists():
            with np.load(scene, allow_pickle=False) as z:
                names = [str(n) for n in z["component_names"]]
                if "Galaxy 1 · nucleus" in names:
                    sel = z["component"] == names.index("Galaxy 1 · nucleus")
                    nuc_kpc = z["xyz_kpc"][sel, :2].mean(axis=0)
        nucleus = (centre + nuc_kpc[0]/kpp, centre + nuc_kpc[1]/kpp)
    else:
        normal = _rz(np.deg2rad(90 - s["disk_pa_deg"])) @ _rx(np.deg2rad(s["inclination_deg"])) @ np.array([0., 0., 1.])
        nucleus = (centre, centre)
    inc, pa = disk_geometry_from_normal(normal)
    return dict(nucleus=(float(nucleus[0]), float(nucleus[1])), inclination_deg=inc, pa_deg=pa,
                kpc_per_pix=kpp, name=d.name, merger=bool(m.get("enabled")))


# ── the config ─────────────────────────────────────────────────────────────
def load_template(path: str | Path = AGNPIPE_TEMPLATE) -> dict:
    import yaml
    data = yaml.safe_load(Path(path).read_text()) or {}
    return data


def build_config(*, name: str, csv_path: str | Path, z: float | None, resolving_power: float | None,
                 nucleus: tuple[float, float], inclination_deg: float, pa_deg: float,
                 kpc_per_pix: float | None = None, stellar_region: int | None = None,
                 pin_kinemetry: bool = False, template: dict | None = None) -> dict:
    """agnpipe config dict: agnpipe's template with this source's values filled in."""
    if not 0 <= inclination_deg <= 90:
        raise AGNPipeHandoffError("Inclination must be in [0, 90]°.")
    if kpc_per_pix is not None and not kpc_per_pix > 0:
        raise AGNPipeHandoffError("kpc per spaxel must be positive (leave blank to use cosmology).")
    cfg = copy.deepcopy(template if template is not None else load_template())
    src = cfg.setdefault("source", {})
    src.update(name=str(name), csv=str(Path(csv_path).resolve()), fits=None,
               z=None if z is None or not np.isfinite(z) else float(z),
               resolving_power=None if resolving_power is None or not np.isfinite(resolving_power)
               else float(resolving_power))
    geo = cfg.setdefault("geometry", {})
    geo.update(nucleus_x=float(nucleus[0]), nucleus_y=float(nucleus[1]),
               inclination_deg=float(inclination_deg), pa_deg=float(pa_deg) % 180.0)
    if kpc_per_pix is not None: geo["kpc_per_pix"] = float(kpc_per_pix)
    else: geo.pop("kpc_per_pix", None)
    dyn = cfg.setdefault("dynamics", {})
    if stellar_region is None:
        dyn["rot_method"] = "none"  # kinemetry needs a stellar LOSVD map
    else:
        dyn["stellar_region"] = int(stellar_region)
    if pin_kinemetry:
        dyn["kin_pa_deg"] = float(pa_deg) % 180.0
        dyn["kin_q"] = float(max(np.cos(np.deg2rad(inclination_deg)), 1e-3))
    return cfg


def validate_with_agnpipe(cfg: dict) -> None:
    """Run agnpipe's own validator when it is importable (it is the authority)."""
    try:
        from kcwi_outflow.config import from_dict, ConfigError
    except ImportError:
        return
    try:
        from_dict(cfg)
    except ConfigError as exc:
        raise AGNPipeHandoffError(f"agnpipe rejects this config: {exc}") from exc


def unique_path(path: str | Path) -> Path:
    """`path` if free, else `stem_2.ext`, `stem_3.ext`, … — never an existing file."""
    path = Path(path)
    if not path.exists(): return path
    m = re.fullmatch(r"(.*)_(\d+)", path.stem)
    base, n = (m.group(1), int(m.group(2))) if m else (path.stem, 1)
    while True:
        n += 1
        candidate = path.with_name(f"{base}_{n}{path.suffix}")
        if not candidate.exists(): return candidate


def write_config(cfg: dict, path: str | Path) -> Path:
    import yaml
    path = unique_path(path)
    header = ("# agnpipe run config written by HyperCube's 'Open in AGNPipe'.\n"
              "# Source and geometry values come from the fit; everything else is agnpipe/config.yaml.\n")
    path.write_text(header + yaml.safe_dump(cfg, sort_keys=False))
    return path


def handoff_paths(cube_path: str | Path | None, source_name: str, out_dir: str | Path | None = None) -> tuple[Path, Path]:
    """(fit CSV, config YAML) paths in `<cube dir>/agnpipe/`, never overwriting earlier runs."""
    stem = re.sub(r"[^A-Za-z0-9._+-]+", "_", Path(cube_path).stem if cube_path else (source_name or "cube"))
    base = Path(out_dir) if out_dir else (Path(cube_path).parent/"agnpipe" if cube_path else Path.cwd()/"agnpipe")
    base.mkdir(parents=True, exist_ok=True)
    csv_path = unique_path(base/f"{stem}_Fit.csv")
    cfg_path = unique_path(base/f"{stem}_agnpipe.yaml")
    return csv_path, cfg_path


def launch_command(config_path: str | Path, python: str) -> list[str]:
    """Command that opens agnpipe's GUI on this config (same interpreter as HyperCube)."""
    return [python, "-m", "kcwi_outflow.cli", "gui", str(config_path)]
