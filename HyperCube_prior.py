"""Qt-free runtime for the CiK learned prior (CiK_Spec §4, §8; SPEC_ML_integration §2).

torch is an OPTIONAL import: without it (or without a bundle) nothing here is
used and HyperCube fits exactly as before. With it:

    bundle = load_bundle("cik/models/cik_v0")          # refuses a bundle that fails its battery
    cmap = bundle.encode_cube(cube, wave, z, R)         # once per cube: context + OOD maps
    spec = bundle.prior_spec(cmap, wave, z, R, lam=1.0) # small, picklable, for the kernel/workers
    prior = spaxel_prior(spec, x, y)                    # what fit_one_spaxel receives

`SpaxelPrior.residual(M)` is the single seam's extra residual element
(CiK_Spec §4.1): r = sqrt(2λ·max(0, lnp_max − ln p(M|C))), so Σr² adds
−2λ·ln p up to a constant wherever ln p < lnp_max — penalized least squares
equal to MAP under the §2.1 posterior. ln p is clamped below at ln_p_min and
a non-finite or unscorable M contributes 0 (CiK_Spec §4.4): the prior can
never crash or poison a fit.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ROOT/"cik"/"models"


def _current_bundle() -> Path:
    """`cik/models/CURRENT` names the bundle the GUI uses (one line); else cik_v0."""
    ptr = MODELS/"CURRENT"
    if ptr.exists():
        name = ptr.read_text().strip()
        if name and (MODELS/name/"manifest.json").exists(): return MODELS/name
    return MODELS/"cik_v0"


DEFAULT_BUNDLE = _current_bundle()


class PriorUnavailable(RuntimeError):
    """The ML prior cannot be used (no torch, no bundle, failed self-test, basis mismatch)."""


def available() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        import zuko  # noqa: F401
    except Exception as exc:
        return False, f"ML prior unavailable — install torch and zuko ({type(exc).__name__})"
    return True, ""


# ── bundle ─────────────────────────────────────────────────────────────────
_BUNDLES: dict = {}  # per-process cache: workers load once in _worker_init


def load_bundle(path=DEFAULT_BUNDLE, self_test: bool = True) -> "Bundle":
    path = Path(path).resolve()
    if str(path) in _BUNDLES: return _BUNDLES[str(path)]
    ok, why = available()
    if not ok: raise PriorUnavailable(why)
    if not (path/"manifest.json").exists(): raise PriorUnavailable(f"no CiK bundle at {path}")
    import torch
    torch.set_num_threads(1)  # deterministic, and N workers must not oversubscribe
    from cik.ml.canonical import Basis
    from cik.ml.models import Encoder, Referee
    man = json.loads((path/"manifest.json").read_text())
    basis = Basis(**man["basis"])
    enc = Encoder(basis.n, man["c_dim"], man["n_aux"], man.get("n_scalars", 3))
    enc.load_state_dict(torch.load(path/"encoder.pt", map_location="cpu"))
    k, D = man["k"], basis.n
    ref = Referee(np.zeros(D), np.zeros((k, D)), np.zeros(k), np.ones(k), 1.0, man.get("context_dim", man["c_dim"]),
                  transforms=man["flow"]["transforms"], hidden=tuple(man["flow"]["hidden"]))
    ref.load_state_dict(torch.load(path/"referee.pt", map_location="cpu"))
    enc.eval(); ref.eval()
    b = Bundle(path, man, basis, enc, ref)
    if self_test: b.self_test()
    _BUNDLES[str(path)] = b
    return b


@dataclass
class ContextMap:
    C: np.ndarray            # (ny, nx, c_dim)
    m2: np.ndarray           # (ny, nx) Mahalanobis² of C to the training contexts
    ood: np.ndarray          # (ny, nx) bool: prior switched off here
    canon_peak_yx: tuple
    version: str
    weight: np.ndarray | None = None   # (ny, nx) support weight in [0, 1]: min over detectors
    limiting: np.ndarray | None = None # (ny, nx) name of the detector that set the weight
    m2_by: dict | None = None          # detector → (ny, nx) Mahalanobis²


@dataclass
class Bundle:
    path: Path
    manifest: dict
    basis: object
    encoder: object
    referee: object

    @property
    def version(self) -> str:
        return f"{self.manifest['regime']}:{self.manifest['version']}"

    def self_test(self, tol: float = 1e-3) -> None:
        """Re-score the shipped battery; refuse the bundle if anything moved or went non-finite."""
        import torch
        bat = json.loads((self.path/"battery.json").read_text())
        C = torch.tensor(bat["controls"]["C"])
        with torch.no_grad():
            lp0 = self.referee.log_prob(torch.tensor(bat["controls"]["c"]), C).numpy()
            if abs(float(np.median(lp0)) - bat["summary"]["control_median_lnp"]) > tol*max(1, abs(bat["summary"]["control_median_lnp"])):
                raise PriorUnavailable("CiK bundle self-test failed: control log-probabilities changed")
            for name, case in bat["cases"].items():
                lp = self.referee.log_prob(torch.tensor(case["c"]), C).numpy()
                if not np.all(np.isfinite(lp)):
                    raise PriorUnavailable(f"CiK bundle self-test failed: non-finite ln p for {name}")

    def scorer(self):
        """ln p(c, C, T) for the hot loop, in FLOAT64 (finite-difference Jacobians of a
        float32 ln p ≈ 400 are mostly rounding noise), traced to TorchScript; eager if
        tracing is unavailable. Takes batches: c (n, D), C (n, c_dim)."""
        if getattr(self, "_scorer", None) is None:
            import copy
            import torch
            ref = copy.deepcopy(self.referee).double().eval()

            class _LP(torch.nn.Module):
                def __init__(s): super().__init__(); s.r = ref
                def forward(s, c, C, T): return s.r.log_prob(c, C, T)
            try:
                import warnings
                # Defensive: no fused re-optimization after warm-up, so the graph that runs
                # is the graph that was checked against eager. (The serial ≠ parallel drift
                # found 2026-11-05 was the BLAS operator product, fixed in `logp_batch`.)
                torch._C._jit_set_profiling_executor(False)
                torch._C._jit_set_texpr_fuser_enabled(False)
                with warnings.catch_warnings(), torch.inference_mode():
                    warnings.simplefilter("ignore")
                    c0 = ref.mean[None].clone().repeat(3, 1); C0 = torch.zeros(3, self.manifest["c_dim"], dtype=torch.float64)
                    traced = torch.jit.trace(_LP().eval(), (c0, C0, torch.tensor(1.0, dtype=torch.float64)),
                                             check_trace=False)
                    c1, C1 = c0[:1] + 0.01, C0[:1] + 0.1
                    if float(traced(c1, C1, torch.tensor(2.0, dtype=torch.float64))) != float(ref.log_prob(c1, C1, 2.0)):
                        raise RuntimeError("traced referee disagrees with eager")
                self._scorer = lambda c, C, T: traced(c, C, torch.tensor(float(T), dtype=torch.float64))
            except Exception:
                self._scorer = lambda c, C, T: ref.log_prob(c, C, T)
        return self._scorer

    def operator(self, wave_obs, z, R):
        from cik.ml.canonical import operator
        return operator(self.basis, wave_obs, z, R)

    @property
    def needs_first_pass(self) -> bool:
        """True for bundles whose context includes the neighbours' first-pass fits (cik.ml.nbfit)."""
        return bool(self.manifest.get("nbfit"))

    def encode_cube(self, cube, wave_obs, z, R, batch: int = 256, progress=None,
                    first_pass=None) -> ContextMap:
        """The precompute pass (CiK_Spec §8): canonical cube → patches → C for every spaxel.

        `first_pass`: result rows of an ordinary (prior-off) fit of this cube — required by
        bundles with `nbfit`, whose context also summarises each spaxel's neighbours' fits."""
        import torch
        from cik.ml.features import get as features_for
        cube_maps, patches, _ = features_for(self.manifest.get("context_features", "v1"))
        A = self.operator(wave_obs, z, R)
        cube = np.nan_to_num(np.asarray(cube, dtype=np.float64))
        canon = np.einsum("kl,lyx->yxk", A, cube)
        maps = cube_maps(canon)
        ny, nx, _ = canon.shape
        yx = np.array([(y, x) for y in range(ny) for x in range(nx)])
        from cik.ml.features import input_stats
        dets = self.manifest.get("ood_detectors")
        Cs, feats = [], {k: [] for k in ("input", "conv", "hidden", "C")}
        # (with nbfit, "C" is replaced below by the full context and "nbfit" added)
        for i in range(0, len(yx), batch):
            p, s = patches(canon.astype(np.float32), yx[i:i + batch], maps, self.manifest["radius"])
            with torch.no_grad():
                L = self.encoder.layers(torch.as_tensor(p), torch.as_tensor(s))
            Cs.append(L["C"].numpy())
            if dets:
                feats["input"].append(input_stats(p, s))
                for k in ("conv", "hidden", "C"): feats[k].append(L[k].numpy())
            if progress: progress(min(i + batch, len(yx)), len(yx))
        C = np.concatenate(Cs).reshape(ny, nx, -1)
        if self.needs_first_pass:
            if first_pass is None or len(first_pass) == 0:
                raise PriorUnavailable("this CiK bundle needs an ordinary first-pass fit of the cube "
                                       "(the neighbours' fits are part of its context)")
            import pandas as pd
            from cik.ml.nbfit import neighbour_features, summary_maps
            fmaps, fvalid = summary_maps(pd.DataFrame(first_pass), (ny, nx))
            nb = neighbour_features(fmaps, fvalid, yx).reshape(ny, nx, -1)
            C = np.concatenate([C, nb], axis=-1)
            if dets:
                feats["nbfit"] = [nb.reshape(ny*nx, -1)]
                feats["C"] = [C.reshape(ny*nx, -1)]
        o = self.manifest["ood"]
        d = C - np.asarray(o["mean"])
        m2 = np.einsum("yxi,ij,yxj->yx", d, np.asarray(o["icov"]), d)
        peak = maps.get("peak_yx", np.unravel_index(int(np.argmin(m2)), m2.shape))
        if not dets:  # bundles calibrated before the multi-detector check: C only
            w = np.vectorize(lambda v: support_weight(v, o["m2_p99"], o["m2_p999"]))(m2)
            return ContextMap(C=C.astype(np.float32), m2=m2, ood=w == 0, canon_peak_yx=peak,
                              version=self.version, weight=w, limiting=np.full(m2.shape, "C"), m2_by={"C": m2})
        m2_by, ws = {}, {}
        for k, cfg in dets.items():
            X = np.concatenate(feats[k]).astype(np.float64) - np.asarray(cfg["mean"])
            mm = np.einsum("ni,ij,nj->n", X, np.asarray(cfg["icov"]), X).reshape(ny, nx)
            m2_by[k] = mm
            ws[k] = np.vectorize(lambda v, c=cfg: support_weight(v, c["m2_p99"], c["m2_p999"]))(mm)
        names = list(ws)
        stack = np.stack([ws[k] for k in names])
        w = stack.min(axis=0)
        limiting = np.asarray(names)[stack.argmin(axis=0)]
        return ContextMap(C=C.astype(np.float32), m2=m2, ood=w == 0, canon_peak_yx=peak, version=self.version,
                          weight=w, limiting=limiting, m2_by=m2_by)

    def check_model_coverage(self, A: np.ndarray, wave_obs, windows) -> np.ndarray:
        """Raise unless the fit windows cover the whole basis (a truncated M cannot be scored)."""
        from cik.ml.canonical import BasisMismatch, coverage
        lam = np.asarray(wave_obs, dtype=float)
        support = np.zeros(lam.shape, dtype=bool)
        for lo, hi in windows: support |= (lam >= lo) & (lam <= hi)
        cov = coverage(self.basis, A, support)
        if cov.min() < self.basis.min_coverage:
            lo, hi = self.basis.start_A, self.basis.stop_A
            raise BasisMismatch(f"the fit windows must cover rest {lo:.0f}–{hi:.0f} Å for the "
                                f"{self.manifest['regime']} prior (coverage {cov.min():.2f})")
        return cov

    def prior_spec(self, cmap: ContextMap, wave_obs, z, R, lam: float = 1.0,
                   temperature: float = 1.0, windows=None) -> dict:
        """Everything a fit (serial or worker) needs, as plain picklable data."""
        A = self.operator(wave_obs, z, R)
        if windows is not None: self.check_model_coverage(A, wave_obs, windows)
        o = self.manifest["ood"]
        return dict(bundle=str(self.path), version=self.version, lam=float(lam),
                    m2_full=float(o["m2_p99"]), m2_zero=float(o["m2_p999"]),
                    weight=cmap.weight, limiting=cmap.limiting,
                    temperature=float(temperature), A=A.astype(np.float64), C=cmap.C, m2=cmap.m2,
                    ood=cmap.ood, lnp_max=float(self.manifest["lnp_max"]),
                    ln_p_min=float(self.manifest["ln_p_min"]))


# ── per-spaxel prior (what the kernel sees) ─────────────────────────────────
@dataclass
class SpaxelPrior:
    """CiK_Spec §4.3 contract, bound to one spaxel's context."""
    bundle: Bundle
    A: np.ndarray
    C: np.ndarray
    lam: float
    temperature: float
    lnp_max: float
    ln_p_min: float
    ood: bool
    m2: float
    version: str
    ready: bool = True
    lam_requested: float = np.nan
    skip_reason: str | None = None  # set ⇒ the kernel runs the ordinary fit and labels the row
    anneal: tuple = (10.0, 3.0)   # softened passes before the real one (HyperCube_fit.cik_prior_fit)
    anneal_nfev: int = 150        # evaluation budget per softened pass
    final_nfev: int = 400         # … and for the final pass at the prior's own temperature
    tol: float = 1e-7             # ftol = xtol for every prior-on pass
    _cache: dict = field(default_factory=dict)

    def tempered(self, T: float) -> "SpaxelPrior":
        """The same prior with its temperature multiplied by T (T > 1 is softer)."""
        from dataclasses import replace
        return replace(self, temperature=self.temperature*T, _cache={})

    def logp_batch(self, models) -> np.ndarray:
        """ln p(M | C) for several model spectra at once (rows); NaN where unscorable."""
        import torch
        Ms = np.atleast_2d(np.asarray(models, dtype=np.float64))
        # numpy's own loops, not BLAS: a BLAS kernel may round differently depending on
        # memory alignment (the operator arrives unpickled in workers), and the prior-on
        # optimizer turns last-bit differences into different optima (parallel ≠ serial).
        c = np.einsum("nl,kl->nk", Ms, self.A, optimize=False)
        s = np.mean(np.abs(c), axis=1)
        ok = np.all(np.isfinite(Ms), axis=1) & (s > 0)
        out = np.full(len(Ms), np.nan)
        if ok.any():
            with torch.inference_mode():
                cn = torch.as_tensor(c[ok]/s[ok, None], dtype=torch.float64)
                C = torch.as_tensor(self.C, dtype=torch.float64)[None].expand(int(ok.sum()), -1)
                lp = self.bundle.scorer()(cn, C, self.temperature).numpy()
            out[ok] = np.where(np.isfinite(lp), np.maximum(lp, self.ln_p_min), np.nan)
        return out

    def logp(self, model_spectrum) -> float:
        """ln p(M | C) of a model spectrum on the fit's wavelength grid (any flux scale)."""
        m = np.asarray(model_spectrum, dtype=np.float64)
        key = m.tobytes()
        if key in self._cache: return self._cache[key]
        lp = float(self.logp_batch(m[None])[0])
        if len(self._cache) > 64: self._cache.clear()
        self._cache[key] = lp
        return lp

    def residual_batch(self, models) -> np.ndarray:
        """Pseudo-residual per model (0 where unscorable or λ = 0)."""
        Ms = np.atleast_2d(models)
        if self.lam <= 0: return np.zeros(len(Ms))
        lp = self.logp_batch(Ms)
        return np.where(np.isfinite(lp), np.sqrt(2.0*self.lam*np.maximum(0.0, self.lnp_max - np.nan_to_num(lp))), 0.0)

    def residual(self, model_spectrum) -> np.ndarray:
        """One pseudo-residual element; always length 1 so the optimizer's vector is fixed."""
        if self.lam <= 0: return np.zeros(1)
        lp = self.logp(model_spectrum)
        if not np.isfinite(lp): return np.zeros(1)
        return np.array([np.sqrt(2.0*self.lam*max(0.0, self.lnp_max - lp))])


def support_weight(m2: float, m2_full: float, m2_zero: float) -> float:
    """1 inside the training contexts' 99th-percentile Mahalanobis², 0 beyond the 99.9th,
    linear between. The prior acts only where it has evidence; outside, the fit is the
    ordinary one. Depends on the CONTEXT only, never on the spaxel's data (CiK_Spec §10).
    The taper avoids a hard seam between prior-on and prior-off spaxels on maps."""
    if not np.isfinite(m2): return 0.0
    if m2 <= m2_full: return 1.0
    if m2 >= m2_zero: return 0.0
    return float((m2_zero - m2)/(m2_zero - m2_full))


def spaxel_prior(spec: dict, x: int, y: int) -> SpaxelPrior:
    b = load_bundle(spec["bundle"], self_test=False)
    m2 = float(spec["m2"][y, x])
    if spec.get("weight") is not None:
        w = float(spec["weight"][y, x])
        why = f"ood-{spec['limiting'][y, x]}"
    elif "m2_zero" in spec:
        w, why = support_weight(m2, spec["m2_full"], spec["m2_zero"]), "ood-C"
    else:
        w, why = (0.0 if spec["ood"][y, x] else 1.0), "ood-C"
    return SpaxelPrior(bundle=b, A=spec["A"], C=np.asarray(spec["C"][y, x], dtype=np.float32),
                       lam=spec["lam"]*w, lam_requested=spec["lam"], temperature=spec["temperature"],
                       lnp_max=spec["lnp_max"], ln_p_min=spec["ln_p_min"], ood=bool(spec["ood"][y, x]),
                       m2=m2, version=spec["version"],
                       skip_reason=(why if w == 0.0 and spec["lam"] > 0 else None))
