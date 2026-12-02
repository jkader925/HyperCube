"""Qt-free S/N-weighted neighbour averaging of ordinary per-spaxel fits.

Each spaxel's fitted parameter becomes a weighted mean of its own value and its 8
neighbours' (same line, same region):

    p̂ = (w₀ p₀ + k Σ wᵢ pᵢ) / (w₀ + k Σ wᵢ),     w = (S/N)²,  S/N = amp_fit / noise_median

so a bright spaxel keeps its own answer and a faint one borrows from brighter
neighbours. k sets how much is borrowed (k = 0 is the ordinary fit).

Why it exists (CiK gate, 2026-11-06): on velocity, this average of ORDINARY fits is
more accurate than CiK v0.3/v0.4 at S/N 2–8 for the same neighbour-correlation of
errors. It is the baseline any learned spatial method has to beat.

The price, shared by every method that borrows from neighbours: errors become
CORRELATED between neighbours (a patch can be wrong together, which on a map looks
like structure), and the effective spatial resolution coarsens. `nbavg_self_frac`
says how much of each value is the spaxel's own.

Applied IN PLACE with the originals kept in `<column>_ordinary`, so maps, CSV export
and the agnpipe hand-off see the averaged values; `revert` restores them exactly.
Velocity and centroid are kept consistent (the centroid is rescaled with the velocity).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import convolve

C_KMS = 299792.458
PARAMS = {"velocity": "vel_fit", "sigma": "sigma_fit", "amplitude": "amp_fit"}
PROVENANCE = ("nbavg_k", "nbavg_self_frac", "nbavg_n_neighbours", "nbavg_params")


def _snr(frame: pd.DataFrame) -> np.ndarray:
    """Peak S/N of each line row: fitted amplitude over the fit's per-pixel noise."""
    amp = pd.to_numeric(frame.get("amp_fit"), errors="coerce").to_numpy(float)
    noise = pd.to_numeric(frame.get("noise_median", np.nan), errors="coerce").to_numpy(float)
    snr = np.where((noise > 0) & np.isfinite(noise), amp/np.where(noise > 0, noise, np.nan), np.nan)
    if "amp_std" in frame:  # fallback when no noise model was recorded
        std = pd.to_numeric(frame["amp_std"], errors="coerce").to_numpy(float)
        snr = np.where(np.isfinite(snr), snr, np.where(std > 0, amp/std, np.nan))
    return np.clip(snr, 0, None)


def is_applied(df_fit: pd.DataFrame) -> bool:
    return isinstance(df_fit, pd.DataFrame) and "nbavg_k" in df_fit.columns


def apply(df_fit: pd.DataFrame, k: float = 0.1, params=("velocity", "sigma")) -> pd.DataFrame:
    """A copy of `df_fit` with `params` neighbour-averaged (originals kept). Re-applying
    starts again from the ordinary values, never from an already-averaged map."""
    if not 0 <= k <= 10: raise ValueError("neighbour weight k must be in [0, 10]")
    unknown = set(params) - set(PARAMS)
    if unknown: raise ValueError(f"unknown parameter(s) {sorted(unknown)}; choose from {sorted(PARAMS)}")
    out = revert(df_fit) if is_applied(df_fit) else df_fit.copy()
    cols = [PARAMS[p] for p in params]
    fitted = out.dropna(subset=["spaxel_x", "spaxel_y"]).copy()
    if "LineID" not in fitted or fitted.empty: return out
    xs = pd.to_numeric(fitted["spaxel_x"], errors="coerce").astype(int)
    ys = pd.to_numeric(fitted["spaxel_y"], errors="coerce").astype(int)
    ny, nx = int(ys.max()) + 1, int(xs.max()) + 1
    kernel = np.full((3, 3), float(k)); kernel[1, 1] = 1.0
    nb_kernel = np.ones((3, 3)); nb_kernel[1, 1] = 0.0
    snr_all = _snr(fitted)
    group_keys = ["LineID"] + (["region_ID"] if "region_ID" in fitted else [])
    for c in cols:
        if c in out.columns and f"{c}_ordinary" not in out.columns:
            out[f"{c}_ordinary"] = out[c]
    if "vel_fit" in cols and "cen_fit" in out.columns and "cen_fit_ordinary" not in out.columns:
        out["cen_fit_ordinary"] = out["cen_fit"]
    self_frac = pd.Series(np.nan, index=out.index)
    n_nb = pd.Series(np.nan, index=out.index)
    for _, g in fitted.groupby(group_keys):
        idx = g.index
        gx, gy = xs.loc[idx].to_numpy(), ys.loc[idx].to_numpy()
        w = np.zeros((ny, nx))
        s = snr_all[fitted.index.get_indexer(idx)]
        ok = np.isfinite(s)
        w[gy[ok], gx[ok]] = s[ok]**2
        den = convolve(w, kernel, mode="constant")
        frac = np.divide(w, den, out=np.full_like(w, np.nan), where=den > 0)
        present = np.zeros((ny, nx)); present[gy[ok], gx[ok]] = 1.0
        nn = convolve(present, nb_kernel, mode="constant")
        self_frac.loc[idx] = frac[gy, gx]
        n_nb.loc[idx] = nn[gy, gx]
        for c in cols:
            if c not in out.columns: continue
            v = np.zeros((ny, nx))
            vals = pd.to_numeric(out.loc[idx, c], errors="coerce").to_numpy(float)
            good = ok & np.isfinite(vals)
            ww = np.zeros((ny, nx)); ww[gy[good], gx[good]] = s[good]**2
            v[gy[good], gx[good]] = vals[good]*s[good]**2
            num = convolve(v, kernel, mode="constant")
            dd = convolve(ww, kernel, mode="constant")
            avg = np.divide(num, dd, out=np.full_like(num, np.nan), where=dd > 0)
            new = np.where(good, avg[gy, gx], vals)   # rows without S/N keep their own value
            out.loc[idx, c] = new
    if "vel_fit" in cols and "cen_fit" in out.columns:
        v0 = pd.to_numeric(out["vel_fit_ordinary"], errors="coerce")
        v1 = pd.to_numeric(out["vel_fit"], errors="coerce")
        c0 = pd.to_numeric(out["cen_fit_ordinary"], errors="coerce")
        out["cen_fit"] = c0*(1 + v1/C_KMS)/(1 + v0/C_KMS)
    out["nbavg_k"] = float(k)
    out["nbavg_self_frac"] = self_frac
    out["nbavg_n_neighbours"] = n_nb
    out["nbavg_params"] = "+".join(params)
    return out


def revert(df_fit: pd.DataFrame) -> pd.DataFrame:
    """The ordinary fit back, exactly: originals restored, provenance dropped."""
    out = df_fit.copy()
    for c in [c for c in out.columns if c.endswith("_ordinary")]:
        out[c[:-len("_ordinary")]] = out[c]
        out = out.drop(columns=c)
    return out.drop(columns=[c for c in PROVENANCE if c in out.columns])
