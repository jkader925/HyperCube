"""HyperCube_NeighborAverage: S/N-weighted neighbour averaging of ordinary fits."""
import numpy as np
import pandas as pd
import pytest

import HyperCube_NeighborAverage as NA

C = NA.C_KMS


def _frame(vel, snr, lines=("H_alpha_6563",), rest=6562.819, z=0.03, noise=1.0):
    rows = []
    ny, nx = vel.shape
    for li, name in enumerate(lines):
        for y in range(ny):
            for x in range(nx):
                cen = rest*(1 + z)*(1 + vel[y, x]/C)
                rows.append(dict(spaxel_x=x, spaxel_y=y, LineID=float(li), region_ID=0, LineName=name,
                                 amp_fit=snr[y, x]*noise, noise_median=noise, vel_fit=vel[y, x],
                                 cen_fit=cen, sigma_fit=2.0 + 0.01*x, amp_std=noise))
    return pd.DataFrame(rows)


def test_k0_is_the_ordinary_fit_and_revert_is_exact():
    rng = np.random.default_rng(0)
    vel = rng.normal(0, 30, (6, 7)); snr = rng.uniform(1, 20, (6, 7))
    df = _frame(vel, snr)
    out = NA.apply(df, k=0.0)
    np.testing.assert_allclose(out.vel_fit, df.vel_fit)
    back = NA.revert(NA.apply(df, k=0.5, params=("velocity", "sigma", "amplitude")))
    pd.testing.assert_frame_equal(back[df.columns], df)
    assert list(back.columns) == list(df.columns)


def test_faint_spaxels_borrow_bright_neighbours_and_noise_drops():
    rng = np.random.default_rng(1)
    truth = np.full((20, 20), 100.0)
    snr = np.where(rng.random((20, 20)) < 0.5, 3.0, 20.0)
    vel = truth + rng.normal(0, 1, truth.shape)*60/snr     # σ_v ∝ 1/S/N
    df = _frame(vel, snr)
    out = NA.apply(df, k=0.3)
    faint = df.amp_fit < 10
    assert np.std(out.vel_fit[faint] - 100) < 0.6*np.std(df.vel_fit[faint] - 100)
    # Bright spaxels keep far more of their own value than faint ones (S/N² weights).
    bright = ~faint
    assert np.median(out.nbavg_self_frac[bright]) > 10*np.median(out.nbavg_self_frac[faint])


def test_centroid_follows_the_averaged_velocity_and_lines_stay_separate():
    vel = np.zeros((5, 5)); vel[2, 2] = 300.0
    snr = np.full((5, 5), 10.0)
    df = _frame(vel, snr, lines=("H_alpha_6563", "[N II]_6583"))
    df.loc[df.LineID == 1, "vel_fit"] = 50.0   # the other line has its own field
    df.loc[df.LineID == 1, "cen_fit"] = 6562.819*1.03*(1 + 50.0/C)
    out = NA.apply(df, k=1.0, params=("velocity",))
    centre = out[(out.spaxel_x == 2) & (out.spaxel_y == 2)]
    ha = centre[centre.LineID == 0].iloc[0]
    assert ha.vel_fit == pytest.approx(300.0/9, rel=1e-9)
    assert ha.cen_fit == pytest.approx(6562.819*1.03*(1 + ha.vel_fit/C), rel=1e-12)
    assert (out[out.LineID == 1].vel_fit == 50.0).all()     # untouched by Hα's neighbours
    assert (out.sigma_fit == df.sigma_fit).all()           # not requested


def test_reapplying_starts_from_the_ordinary_values():
    rng = np.random.default_rng(2)
    df = _frame(rng.normal(0, 30, (8, 8)), rng.uniform(2, 10, (8, 8)))
    once = NA.apply(df, k=0.2)
    twice = NA.apply(NA.apply(df, k=0.9), k=0.2)
    np.testing.assert_allclose(once.vel_fit, twice.vel_fit)


def test_rows_without_a_noise_model_keep_their_value():
    rng = np.random.default_rng(3)
    df = _frame(rng.normal(0, 30, (4, 4)), rng.uniform(2, 10, (4, 4)))
    df.loc[0, ["noise_median", "amp_std"]] = np.nan
    out = NA.apply(df, k=1.0)
    assert out.loc[0, "vel_fit"] == df.loc[0, "vel_fit"]
