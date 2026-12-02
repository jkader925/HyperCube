"""HyperCube → agnpipe hand-off (HyperCube_AGNPipe): config contents and geometry."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

import HyperCube_AGNPipe as hca

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"agnpipe"/"src"))


def test_multi_component_lines_flags_shared_rest_wavelengths():
    single = pd.DataFrame({"Line_Name": ["Ha", "NII6583"], "Rest Wavelength": [6562.8, 6583.5]})
    assert hca.multi_component_lines(single) == []
    double = pd.DataFrame({"Line_Name": ["OIII5007", "OIII5007_b", "Hb"],
                           "Rest Wavelength": [5006.84, 5006.84, 4861.3]})
    assert hca.multi_component_lines(double) == ["OIII5007", "OIII5007_b"]


def test_stellar_region_is_the_reddest_stellar_one():
    cont = pd.DataFrame({"cont_type": ["stellar", "linear", "stellar"], "x2": [4000., 7000., 6900.]})
    assert hca.stellar_region_index(cont) == 2
    assert hca.stellar_region_index(pd.DataFrame({"cont_type": ["linear"], "x2": [1.]})) is None


def test_nucleus_is_the_white_light_peak_not_a_line():
    cube = np.ones((200, 30, 40))
    yy, xx = np.mgrid[:30, :40]
    cube += 5*np.exp(-((xx-27)**2 + (yy-11)**2)/8.)[None]     # continuum peak
    cube[100:103, 3, 3] = 1e4                                   # a bright line elsewhere
    assert hca.nucleus_from_cube(cube) == (27., 11.)


@pytest.mark.parametrize("inc,pa", [(0., 30.), (55., 35.), (80., 120.), (30., 300.)])
def test_disk_geometry_matches_the_generator_rotation(inc, pa):
    from cik.data.sim.merger import view_rotation
    normal = view_rotation(inc, pa) @ np.array([0., 0., 1.])
    got_inc, got_pa = hca.disk_geometry_from_normal(normal)
    assert got_inc == pytest.approx(inc, abs=1e-9)
    if inc > 0:  # major axis: sky PA (N through E) → CCW from +x(east)
        assert got_pa == pytest.approx((90 - pa) % 180, abs=1e-9)


def _mock(tmp_path, merger=False):
    from cik.data.sim.config import SimulationConfig, preset
    from cik.data.sim.generator import export_cube, generate_cube
    cfg = preset("Merger (ULIRG-like)") if merger else SimulationConfig()
    cfg.scene.n_clouds, cfg.observation.npix = 3000, 16
    return cfg, export_cube(generate_cube(cfg), tmp_path/("merger" if merger else "iso"))


def test_mock_geometry_isolated(tmp_path):
    cfg, path = _mock(tmp_path)
    g = hca.mock_geometry(path)
    assert g["nucleus"] == (7.5, 7.5)
    assert g["inclination_deg"] == pytest.approx(cfg.scene.inclination_deg)
    assert g["pa_deg"] == pytest.approx((90 - cfg.scene.disk_pa_deg) % 180)
    assert g["kpc_per_pix"] == pytest.approx(cfg.observation.fov_kpc/16)


def test_mock_geometry_merger_finds_nucleus_1(tmp_path):
    from cik.data.sim import merger as M
    cfg, path = _mock(tmp_path, merger=True)
    g = hca.mock_geometry(path)
    kpp = cfg.observation.fov_kpc/16
    true = M.integrate(cfg).centers[0][:2]/kpp + 7.5
    np.testing.assert_allclose(g["nucleus"], true, atol=0.05)  # nuclear cloud scatter
    assert g["merger"]


def test_real_cube_is_not_a_mock(tmp_path):
    from astropy.io import fits
    path = tmp_path/"real.fits"
    fits.PrimaryHDU(np.zeros((3, 4, 4)), header=fits.Header({"INSTRUME": "KCWI"})).writeto(path)
    (tmp_path/"config.json").write_text("{}")
    assert hca.mock_geometry(path) is None


def test_config_is_agnpipe_valid_and_keeps_its_assumptions(tmp_path):
    pytest.importorskip("kcwi_outflow")
    from kcwi_outflow.config import from_dict
    template = hca.load_template()
    cfg = hca.build_config(name="X", csv_path=tmp_path/"x.csv", z=0.04, resolving_power=1200.,
                           nucleus=(19.5, 19.5), inclination_deg=55., pa_deg=235., kpc_per_pix=0.5,
                           stellar_region=1, pin_kinemetry=True)
    parsed = from_dict(cfg)
    assert parsed.source.z == 0.04 and parsed.source.resolving_power == 1200.
    assert (parsed.geometry.nucleus_x, parsed.geometry.pa_deg, parsed.geometry.kpc_per_pix) == (19.5, 55., 0.5)
    assert parsed.dynamics.stellar_region == 1 and parsed.dynamics.kin_q == pytest.approx(np.cos(np.deg2rad(55)))
    for section in ("extinction", "density", "abundance", "quality", "segmentation"):
        assert cfg[section] == template[section]  # agnpipe's physics untouched
    none = hca.build_config(name="X", csv_path="x.csv", z=0.04, resolving_power=None,
                            nucleus=(1, 1), inclination_deg=40, pa_deg=0, stellar_region=None)
    assert none["dynamics"]["rot_method"] == "none" and "kpc_per_pix" not in none["geometry"]
    with pytest.raises(hca.AGNPipeHandoffError): hca.build_config(
        name="X", csv_path="x", z=0, resolving_power=0, nucleus=(0, 0), inclination_deg=95, pa_deg=0)


def test_written_configs_never_overwrite_and_load_in_agnpipe(tmp_path):
    pytest.importorskip("kcwi_outflow")
    from kcwi_outflow.config import load_config
    cfg = hca.build_config(name="X", csv_path=tmp_path/"x.csv", z=0.04, resolving_power=2000.,
                           nucleus=(3, 4), inclination_deg=30, pa_deg=10, stellar_region=0)
    a = hca.write_config(cfg, tmp_path/"x_agnpipe.yaml")
    b = hca.write_config(cfg, tmp_path/"x_agnpipe.yaml")
    assert a.name == "x_agnpipe.yaml" and b.name == "x_agnpipe_2.yaml"
    assert load_config(b).geometry.nucleus_y == 4
    csv_path, cfg_path = hca.handoff_paths(tmp_path/"cube.fits", "src")
    assert csv_path.parent == tmp_path/"agnpipe" and csv_path.name == "cube_Fit.csv"
    assert hca.launch_command(cfg_path, "py") == ["py", "-m", "kcwi_outflow.cli", "gui", str(cfg_path)]


@pytest.mark.skipif(not (ROOT/"UGC5101_singlefit.csv").exists(), reason="needs the UGC 5101 fit CSV")
def test_end_to_end_agnpipe_derivation_uses_the_scale_override(tmp_path):
    pytest.importorskip("kcwi_outflow")
    from kcwi_outflow.config import load_config
    from kcwi_outflow.derive import derived_spaxels
    from kcwi_outflow.io.csv_loader import load_csv
    base = dict(name="UGC 5101", csv_path=ROOT/"UGC5101_singlefit.csv", z=0.039367, resolving_power=4000.,
                nucleus=(73, 61), inclination_deg=45, pa_deg=0, stellar_region=1)
    radii = {}
    for label, kpp in (("cosmo", None), ("override", 1.0)):
        path = hca.write_config({**hca.build_config(**base, kpc_per_pix=kpp), "mc": {"n_samples": 0, "seed": 1}},
                                tmp_path/f"{label}.yaml")
        cfg = load_config(path)
        sp, info = derived_spaxels(load_csv(cfg.source.csv, cfg), cfg)
        radii[label] = (sp["r_proj_kpc"].to_numpy(), info["kpc_per_pix"])
    r_cosmo, k_cosmo = radii["cosmo"]
    r_over, k_over = radii["override"]
    assert k_over == 1.0 and 0.1 < k_cosmo < 0.5
    np.testing.assert_allclose(r_over, r_cosmo/k_cosmo, rtol=1e-12, equal_nan=True)
