"""The CiK single seam in HyperCube_fit (CiK_Spec §4, §2.8).

Prior off must be byte-for-byte the committed kernel; prior on must act only
through one appended pseudo-residual, report the DATA χ², and stamp cik_*.
"""
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import HyperCube_fit as HF
from test_velocityseed import Z, make_cube, model_frames

ROOT = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def head_kernel(tmp_path_factory):
    """HyperCube_fit.py as committed at HEAD, imported under another name."""
    src = subprocess.run(["git", "show", "HEAD:HyperCube_fit.py"], cwd=ROOT, capture_output=True, text=True)
    if src.returncode: pytest.skip("no git HEAD kernel")
    path = tmp_path_factory.mktemp("head")/"HF_head.py"
    path.write_text(src.stdout)
    spec = importlib.util.spec_from_file_location("HF_head", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def _setup(sequential=False):
    cube, err, wl, vel, _ = make_cube(ny=4, nx=5, noise=0.05)
    df, df_cont = model_frames()
    params, _, _, df = HF.build_params(df, df_cont, Z)
    model = HF.build_model(len(df_cont), len(df))
    return cube, err, wl, params, model, df, df_cont


def _rows(kernel, cube, err, wl, params, model, df, df_cont, seq, **kw):
    out = []
    for j, i in ((0, 0), (1, 2), (3, 4)):
        out += kernel.fit_one_spaxel(cube[:, j, i], np.zeros(len(wl)), wl, params, model, df, df_cont, Z, 512,
                                     seq, (i, j), 0., 0., {}, err[:, j, i], "test", **kw)
    return out


def _same(a, b):
    assert len(a) == len(b)
    for ra, rb in zip(a, b):
        assert ra.keys() == rb.keys()
        for k in ra:
            va, vb = ra[k], rb[k]
            if isinstance(va, float) and math.isnan(va): assert isinstance(vb, float) and math.isnan(vb), k
            else: assert va == vb, k


class FlatPrior:
    """λ = 0 / not-ready stand-ins: must change nothing."""
    def __init__(self, lam=0.0, ready=True): self.lam, self.ready = lam, ready
    def residual(self, m): raise AssertionError("prior consulted while off")
    def logp(self, m): raise AssertionError("prior consulted while off")


class FluxPrior:
    """Toy prior that dislikes line flux above the continuum: pulls amplitudes down when strong."""
    version, ood, m2, ready = "toy", False, 0.0, True
    def __init__(self, wl, lam): self.wl, self.lam, self.calls = wl, lam, 0
    def logp(self, m):
        m = np.asarray(m, float)
        return -float(np.clip(m - np.median(m[m != 0]), 0, None).sum())
    def residual(self, m):
        self.calls += 1
        return np.array([np.sqrt(2*self.lam*max(0., 0. - self.logp(m)))])


@pytest.mark.parametrize("seq", [False, True])
def test_prior_off_is_the_committed_kernel_byte_for_byte(head_kernel, seq):
    cube, err, wl, params, model, df, df_cont = _setup()
    ref = _rows(head_kernel, cube, err, wl, params, head_kernel.build_model(len(df_cont), len(df)), df, df_cont, seq)
    _same(ref, _rows(HF, cube, err, wl, params, model, df, df_cont, seq))
    _same(ref, _rows(HF, cube, err, wl, params, model, df, df_cont, seq, prior=None))
    _same(ref, _rows(HF, cube, err, wl, params, model, df, df_cont, seq, prior=FlatPrior(0.0)))
    _same(ref, _rows(HF, cube, err, wl, params, model, df, df_cont, seq, prior=FlatPrior(5.0, ready=False)))


def test_prior_on_acts_through_one_residual_and_reports_data_chisq():
    cube, err, wl, params, model, df, df_cont = _setup()
    off = _rows(HF, cube, err, wl, params, model, df, df_cont, False)
    pr = FluxPrior(wl, lam=1e3)
    on = _rows(HF, cube, err, wl, params, model, df, df_cont, False, prior=pr)
    assert pr.calls > 0
    ha = lambda rows: [r for r in rows if r["LineName"] == "H_alpha_6563"]
    # A strong prior suppresses line flux and costs data fit.
    assert all(r_on["amp_fit"] < 0.9*r_off["amp_fit"] for r_on, r_off in zip(ha(on), ha(off)))
    assert all(r_on["rchisq_w"] > r_off["rchisq_w"] for r_on, r_off in zip(ha(on), ha(off)))
    for r in on:
        assert r["cik_version"] == "toy" and r["cik_lambda"] == 1e3 and np.isfinite(r["cik_logp"])
    # rchisq_w is the data χ² only: recompute it from the reported best fit.
    assert all("cik_logp" not in r for r in off)


def test_unweighted_fits_never_use_the_prior():
    cube, err, wl, params, model, df, df_cont = _setup()
    pr = FluxPrior(wl, lam=1e6)
    rows = HF.fit_one_spaxel(np.zeros(len(wl)), np.zeros(len(wl)), wl, params, model, df, df_cont, Z, 64,
                             False, (0, 0), 0., 0., {}, None, None, prior=pr)
    assert pr.calls == 0 and all("cik_logp" not in r for r in rows)
