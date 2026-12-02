"""HyperCube_prior runtime against the trained bundle (skipped when absent)."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT/"cik"/"models"/"cik_v0"
GATE = sorted((ROOT/"cik"/"ml"/"corpus_v0"/"gate").glob("*.npz"))
pytestmark = pytest.mark.skipif(not (BUNDLE/"referee.pt").exists() or not GATE, reason="no trained CiK bundle")


@pytest.fixture(scope="module")
def env():
    import HyperCube_prior as HP
    d = np.load(GATE[0])
    b = HP.load_bundle(BUNDLE)
    wave, z, R = d["wave_obs"], float(d["z"]), float(d["R"])
    cmap = b.encode_cube(d["observed"], wave, z, R)
    return HP, b, d, wave, z, R, cmap


def test_bundle_loads_and_encodes(env):
    HP, b, d, wave, z, R, cmap = env
    ny, nx = d["observed"].shape[1:]
    assert cmap.C.shape == (ny, nx, b.manifest["c_dim"]) and np.all(np.isfinite(cmap.C))
    assert cmap.ood.mean() < 0.2


def test_physical_spectrum_beats_a_spike_and_guards_hold(env):
    HP, b, d, wave, z, R, cmap = env
    spec = b.prior_spec(cmap, wave, z, R, lam=1.0)
    y, x = cmap.canon_peak_yx
    pr = HP.spaxel_prior(spec, x, y)
    truth = d["noiseless"][:, y, x].astype(float)
    spike = truth.copy(); spike[np.argmin(np.abs(wave/(1 + z) - 6600))] += 3*truth.max()
    assert pr.logp(truth) > pr.logp(spike) + 10
    assert pr.residual(truth).shape == (1,) and pr.residual(truth)[0] >= 0
    assert pr.residual(np.full_like(truth, np.nan))[0] == 0 and pr.residual(np.zeros_like(truth))[0] == 0
    # Scale invariance: the prior never sees the flux scale.
    assert pr.logp(7.3*truth) == pytest.approx(pr.logp(truth), abs=1e-3)


def test_context_matters(env):
    HP, b, d, wave, z, R, cmap = env
    spec = b.prior_spec(cmap, wave, z, R)
    y, x = cmap.canon_peak_yx
    truth = d["noiseless"][:, y, x].astype(float)
    own = HP.spaxel_prior(spec, x, y).logp(truth)
    far = HP.spaxel_prior(spec, 0, 0).logp(truth)
    assert own != far


def test_windows_must_cover_the_basis(env):
    from cik.ml.canonical import BasisMismatch
    HP, b, d, wave, z, R, cmap = env
    with pytest.raises(BasisMismatch):
        b.prior_spec(cmap, wave, z, R, windows=[(6550*(1 + z), 6600*(1 + z))])


def test_parallel_equals_serial_with_the_prior_on(env):
    import HyperCube_fit as HF
    from cik.ml.gate import model_frames
    HP, b, d, wave, z, R, cmap = env
    # Both arms see exactly what a worker sees: the float32 cube and σ, as in the GUI.
    obs = d["observed"].astype(np.float32).astype(np.float64)
    sigma = float(np.float32(d["sigma"]))
    df, df_cont = model_frames(z, R, float(np.percentile(obs, 99)))
    params, _, _, df = HF.build_params(df, df_cont, z)
    model = HF.build_model(len(df_cont), len(df))
    spec = b.prior_spec(cmap, wave, z, R, lam=1.0, windows=[(df_cont.x1[0], df_cont.x2[0])])
    y0, x0 = cmap.canon_peak_yx
    gated = [(x0, y0), (x0 + 3, y0), (x0, y0 + 5), (2, 2)]
    err = np.full_like(obs, sigma).astype(np.float32).astype(np.float64)
    serial = []
    for i, j in gated:
        serial += HF.fit_one_spaxel(obs[:, j, i], np.zeros(len(wave)), wave, params, model, df, df_cont, z, 512,
                                    False, (i, j), 0., 0., {}, err[:, j, i], "t", prior=HP.spaxel_prior(spec, i, j))
    par, _ = HF.run_pool(obs.astype(np.float32), wave, params, df, df_cont, z, R, gated,
                         (np.zeros(4), np.zeros(4)), n_workers=2, err_cube=err.astype(np.float32),
                         sigma_label="t", prior_spec=spec)
    key = lambda r: (r["spaxel_x"], r["spaxel_y"], r["LineName"])
    s, p = sorted(serial, key=key), sorted(par, key=key)
    assert len(s) == len(p) and all("cik_logp" in r for r in p)
    for a, c in zip(s, p):
        assert a["amp_fit"] == pytest.approx(c["amp_fit"], rel=1e-6)
        assert a["vel_fit"] == pytest.approx(c["vel_fit"], abs=1e-4)
        assert a["cik_logp"] == pytest.approx(c["cik_logp"], abs=1e-4)


def test_gate_rebuilds_the_kernel_model_exactly(env):
    """The gate scores M rebuilt from result rows; it must be the kernel's own model."""
    import pandas as pd
    import HyperCube_fit as HF
    from cik.ml.gate import model_frames, model_spectra
    HP, b, d, wave, z, R, cmap = env
    obs, sigma = d["observed"].astype(np.float64), float(d["sigma"])
    df, df_cont = model_frames(z, R, float(np.percentile(obs, 99)))
    params, _, _, df = HF.build_params(df, df_cont, z)
    model = HF.build_model(len(df_cont), len(df))
    y, x = cmap.canon_peak_yx
    rows = HF.fit_one_spaxel(obs[:, y, x], np.zeros(len(wave)), wave, params, model, df, df_cont, z, 512,
                             False, (x, y), 0., 0., {}, np.full(len(wave), sigma), "t")
    M = model_spectra(pd.DataFrame(rows), wave, z)[(x, y)]
    win = (wave >= df_cont.x1[0]) & (wave <= df_cont.x2[0])
    chisq = np.sum(((obs[:, y, x] - M)[win]/sigma)**2)
    dof = rows[0]["noise_npix"] - 11  # slope, intercept + 3 lines × (amp, cen, σ)
    assert chisq/dof == pytest.approx(rows[0]["rchisq_w"], rel=1e-6)
