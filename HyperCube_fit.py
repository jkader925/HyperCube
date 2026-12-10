"""Qt-free per-spaxel fit kernel for HyperCube.

This module holds the pure compute used by both the serial and the parallel
("Fit Cube") paths. It imports ONLY numpy / pandas / lmfit / astropy and the
already-Qt-free HyperCube_ModelFunctions and HyperCube_pPXF modules, so it can be
imported cleanly inside multiprocessing workers (which, under the macOS 'spawn'
start method, re-import the target module) WITHOUT pulling in PyQt5 or launching
the GUI.

The functions here take everything they need as arguments (no module globals from
HyperCube.py, no `self`, no Qt), so a worker process and the main process produce
byte-identical results for the same inputs.
"""

import ast
import os
from multiprocessing import shared_memory

import numpy as np
import pandas as pd
from lmfit import Model, Parameters

import HyperCube_ModelFunctions
import HyperCube_Noise
import HyperCube_FastExpr

# Constraint expressions as compiled bytecode instead of asteval's tree walk:
# bit-identical, ~half of fit time saved (HyperCube_FastExpr). Installed at import
# so the GUI, batch and every spawned pool worker get it. HYPERCUBE_ASTEVAL=1
# turns it off.
HyperCube_FastExpr.install()

try:
    import HyperCube_pPXF as hcppxf
except Exception:        # pPXF optional
    hcppxf = None


C_KMS = 299792.458


def default_workers():
    """Default number of fit-worker processes: every logical CPU but one.

    The one left over keeps the GUI / parent process responsive. Efficiency
    cores are included on purpose: on a 6P+4E Apple-silicon Mac, a 3114-spaxel
    two-component cube took 45.7 s with 9 workers vs 51.7 s with the 6
    performance cores alone (2026-12-02) — slower cores still add throughput.
    """
    return max(1, (os.cpu_count() or 2) - 1)


# ── small helpers (mirrors of the ones in HyperCube.py) ──────────────────────
def _safe_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def _as_float_list(v):
    if v is None:
        return []
    if isinstance(v, str):
        try:
            v = ast.literal_eval(v)
        except Exception:
            return []
    try:
        return [float(z) for z in v]
    except Exception:
        return []


# ── model construction ───────────────────────────────────────────────────────
def shift_line_centroids(params, v_kms):
    """Copy of `params` with every free line centroid Doppler-shifted by `v_kms`.

    The per-spaxel velocity seed (`HyperCube_VelocitySeed`). Finite centroid
    bounds move with the value: a bound anchored on systemic would otherwise
    hold a rotating line away from where the seed just put it. Tied centroids
    (`expr`) follow their reference and are left alone — `set(value=)` would
    clear the tie — and so are centroids the user froze (`vary=False`).
    `init_value` is updated, so the output's `vel_init` records the seed.
    """
    out = params.copy()
    f = 1.0 + float(v_kms) / C_KMS
    for name, p in out.items():
        if not (name.startswith('cen') and name[3:].isdigit()):
            continue
        if p.expr or not p.vary or not np.isfinite(p.value):
            continue
        lo = p.min * f if (p.min is not None and np.isfinite(p.min)) else None
        hi = p.max * f if (p.max is not None and np.isfinite(p.max)) else None
        p.set(min=lo, max=hi, value=p.value * f)
    return out


STELLAR_BASELINE_KEY = '_stellar_baseline'   # (first channel index, float32 array)


def run_pool(cube, wavelengths, params, df, df_cont, z, R, gated, radec,
             n_workers, err_cube=None, sigma_label=None, sequential=False,
             max_nfev=512, stellar_specs=(), stellar_mask=None,
             progress_cb=None, is_cancelled=None, seed_vel=None, prior_spec=None,
             keep_stellar_baselines=False, contaminant=None):
    """Fit `gated` spaxels across a process pool. Returns `(line_rows, stellar_rows)`.

    Lifted out of `FitParamsWindow._fit_cube_parallel`; the only things that
    were Qt there were the progress bar and the cancel flag, so those become
    `progress_cb(done, total)` and `is_cancelled() -> bool`.

    The cube is shared read-only through shared memory and the constant context
    is pickled once per worker, so only small row dicts cross the process
    boundary. `radec` is precomputed `(ras, decs)` — WCS deliberately stays out
    of the workers. `df`/`df_cont` must already have their matplotlib actor
    columns dropped and `df_cont` must be indexed 0..N-1 (fit_one_spaxel looks
    up `region_index` positionally).

    `seed_vel`, if given, is a km/s velocity per `gated` spaxel (NaN = none)
    that shifts that spaxel's line centroids before its fit
    (`shift_line_centroids`). None leaves every task exactly as before.

    `prior_spec` (HyperCube_prior.Bundle.prior_spec) turns the CiK prior on:
    workers load the bundle once in `_worker_init` and bind each spaxel's
    precomputed context. None leaves every task exactly as before.

    `contaminant` (1-D, same length as `wavelengths`) is a field-wide additive
    spectrum fitted in every spaxel with its own free amplitude
    (ContaminantModel). None leaves every task exactly as before.

    `keep_stellar_baselines=True` leaves each stellar row's subtracted baseline
    under STELLAR_BASELINE_KEY (the GUI draws it on hover instead of re-running
    pPXF); by default it is removed, so stellar rows are plain scalars.
    """
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    cube = np.ascontiguousarray(cube)
    shm = shared_memory.SharedMemory(create=True, size=int(cube.nbytes))
    err_shm = None
    try:
        np.ndarray(cube.shape, dtype=cube.dtype, buffer=shm.buf)[:] = cube[:]

        err_ctx = {}
        if err_cube is not None and err_cube.shape == cube.shape:
            err = np.ascontiguousarray(err_cube, dtype=np.float32)
            err_shm = shared_memory.SharedMemory(create=True, size=int(err.nbytes))
            np.ndarray(err.shape, dtype=err.dtype, buffer=err_shm.buf)[:] = err[:]
            err_ctx = dict(err_shm_name=err_shm.name, err_shape=tuple(err.shape),
                           err_dtype=str(err.dtype), sigma_label=sigma_label)

        ctx = dict(
            shm_name=shm.name, shape=tuple(cube.shape), dtype=str(cube.dtype),
            wavelengths=np.asarray(wavelengths, float),
            params_dumps=params.dumps(),
            n_regions=len(df_cont), n_lines=len(np.unique(df['Line_ID'])),
            df=df, df_cont=df_cont, z=z, R=R,
            sequential=bool(sequential), max_nfev=int(max_nfev),
            stellar_specs=list(stellar_specs), stellar_mask=stellar_mask,
            prior_spec=prior_spec, contaminant=contaminant, **err_ctx)

        ras, decs = radec
        tasks = [(int(gated[k][0]), int(gated[k][1]), float(ras[k]), float(decs[k]))
                 for k in range(len(gated))]
        if seed_vel is not None:
            tasks = [t + (float(seed_vel[k]),) for k, t in enumerate(tasks)]
        total = len(tasks)
        print(f'Parallel Fit Cube: {total} spaxels across {n_workers} workers')

        line_rows, stellar_rows, done = [], [], 0
        # Pin BLAS to one thread per worker so N workers do not oversubscribe
        # the cores. Children inherit the environment at import, which is too
        # late to set inside the worker, so pin it in the parent for the pool's
        # lifetime and restore afterwards.
        thr_vars = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                    'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
        saved = {k: os.environ.get(k) for k in thr_vars}
        for k in thr_vars:
            os.environ[k] = '1'
        try:
            ex = ProcessPoolExecutor(max_workers=n_workers,
                                     mp_context=mp.get_context('spawn'),
                                     initializer=_worker_init, initargs=(ctx,))
            try:
                futures = [ex.submit(_worker_fit_one, t) for t in tasks]
                for fut in as_completed(futures):
                    if is_cancelled is not None and is_cancelled():
                        break
                    try:
                        rows, srows = fut.result()
                    except Exception as e:
                        print(f'worker task error: {type(e).__name__}: {e}')
                        rows, srows = [], []
                    line_rows.extend(rows)
                    if not keep_stellar_baselines:
                        for _s in srows:
                            _s.pop(STELLAR_BASELINE_KEY, None)
                    stellar_rows.extend(srows)
                    done += 1
                    if progress_cb is not None and (done % 16 == 0 or done == total):
                        progress_cb(done, total)
            finally:
                cancelled = is_cancelled is not None and is_cancelled()
                ex.shutdown(wait=not cancelled, cancel_futures=True)
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        return line_rows, stellar_rows
    finally:
        for _shm in (shm, err_shm):
            if _shm is None:
                continue
            _shm.close()
            try:
                _shm.unlink()
            except FileNotFoundError:
                pass


def build_params(df, df_cont, z, velocity_updater=None, constraint_applier=None):
    """Build the lmfit `Parameters` for a whole-cube (or single-spaxel) fit.

    Lifted verbatim out of `FitParamsWindow.fit_cube`, where it was inline and
    duplicated in near-identical form by `_fit_single_spaxel_impl` — the two had
    already drifted (see the stellar note below). One implementation now serves
    the GUI, the single-spaxel path and the headless runner.

    Returns `(params, n_regions, n_lines, df)`. `df` comes back because
    `velocity_updater` rewrites its constraints column and the caller needs the
    rewritten frame.

    `velocity_updater(df, z) -> df` and `constraint_applier(df, params)` are
    injected rather than imported so this module stays free of HyperCube.py
    (which pulls in Qt). Pass `HyperCube.update_constraints_with_velocity` and
    `HyperCube.add_dataframe_constraints_to_params`.

    A **stellar** continuum region is a fixed baseline subtracted from the
    spectrum before the line fit, so its model continuum is held at zero. The
    cube path previously left slope/intercept free there, handing the fit a
    spurious linear continuum on top of the already-subtracted stellar one; the
    single-spaxel path did not. This function does what the single-spaxel path
    did.
    """
    params = Parameters()

    # Velocity ties are rewritten to centroid ratios once. This is idempotent
    # (it consumes the `vel ==` forms it matches), which is why the original
    # could call it once per region x line without harm.
    if velocity_updater is not None and 'constraints' in df.columns:
        rest = pd.to_numeric(df.get('Rest Wavelength'), errors='coerce')
        if np.isfinite(rest).any():
            df = velocity_updater(df, z)

    for i, row in df_cont.iterrows():
        region_id = row['region_ID']

        params.add(f'x{i + 1}_start', value=row['x1'], vary=False)
        params.add(f'x{i + 1}_end', value=row['x2'], vary=False)

        _ctype = str(row['cont_type']) if ('cont_type' in df_cont.columns
                                           and pd.notna(row['cont_type'])) else 'linear'
        _kx = _as_float_list(row['knots_x']) if 'knots_x' in df_cont.columns else []
        _ky = _as_float_list(row['knots_y_0']) if 'knots_y_0' in df_cont.columns else []
        _pc = _as_float_list(row['poly_coef_0']) if 'poly_coef_0' in df_cont.columns else []
        is_poly = (_ctype == 'poly' and len(_pc) >= 1)
        is_spline = (_ctype == 'spline' and len(_kx) >= 2 and len(_kx) == len(_ky))
        is_stellar = (_ctype == 'stellar')

        slope = row['Slope_0'] if np.isfinite(row['Slope_0']) else 0
        intercept = row['Intercept_0'] if np.isfinite(row['Intercept_0']) else 0
        if is_stellar:
            slope = intercept = 0

        params.add(f'slope{i + 1}', value=slope,
                   vary=not (is_spline or is_poly or is_stellar))
        params.add(f'intercept{i + 1}', value=intercept,
                   vary=not (is_spline or is_poly or is_stellar))

        if is_poly:
            params.add(f'NP{i + 1}', value=len(_pc), vary=False)
            for j in range(len(_pc)):
                params.add(f'polyc{i + 1}_{j}', value=float(_pc[j]), vary=True)
        else:
            params.add(f'NP{i + 1}', value=0, vary=False)

        if is_spline:
            ptp = (max(_ky) - min(_ky)) if len(_ky) > 1 else 0.0
            _delta = 0.5 * ptp if ptp > 0 else max(abs(np.mean(_ky)), 1.0)
            params.add(f'NK{i + 1}', value=len(_kx), vary=False)
            for k in range(len(_kx)):
                params.add(f'knotx{i + 1}_{k}', value=float(_kx[k]), vary=False)
                params.add(f'knoty{i + 1}_{k}', value=float(_ky[k]), vary=True,
                           min=float(_ky[k]) - _delta, max=float(_ky[k]) + _delta)
        else:
            params.add(f'NK{i + 1}', value=0, vary=False)

        if i < len(df_cont) - 1:
            next_row = df_cont.iloc[i + 1]
            params.add(f'x_int_{i + 1}_start', value=row['x2'], vary=False)
            params.add(f'x_int_{i + 1}_end', value=next_row['x1'], vary=False)
            params.add(f'slope_int_{i + 1}', value=slope, vary=True)
            params.add(f'intercept_int_{i + 1}', value=intercept, vary=True)

        params.add(f'NR{i + 1}', value=len(df[df['region_ID'] == region_id]),
                   vary=False)

    # Gaussians, in model order. Not nested inside the region loop: the original
    # re-added every line once per region, which was merely wasteful, but the
    # result is identical.
    for j, line in enumerate(df.itertuples(), start=1):
        # Cast explicitly: after pd.concat these columns can be object dtype,
        # and lmfit misbehaves silently on non-float initial values.
        _amp = np.float64(line.Amp_0)
        _cen = np.float64(line.Centroid_0)
        _sigma = np.float64(line.Sigma_0)

        def _lim(v):
            v = np.float64(v)
            return v if np.isfinite(v) else None

        if _amp == 0:
            _amp = 1e-30      # give the optimizer something to scale against
        params.add(f'amp{j}', value=_amp, vary=True,
                   min=_lim(line.Amp_0_lowlim), max=_lim(line.Amp_0_highlim))
        params.add(f'cen{j}', value=_cen, vary=True,
                   min=_lim(line.Centroid_0_lowlim), max=_lim(line.Centroid_0_highlim))
        params.add(f'sigma{j}', value=_sigma, vary=True,
                   min=_lim(line.Sigma_0_lowlim), max=_lim(line.Sigma_0_highlim))

    n_regions = len(df_cont)
    n_lines = len(np.unique(df['Line_ID']))

    if constraint_applier is not None:
        constraint_applier(df, params)

    return params, n_regions, n_lines, df


def build_model(n_regions, n_lines):
    """Rebuild the piecewise (continuum + Gaussians) lmfit Model. Matches the
    construction in HyperCube.fit_cube."""
    maker = HyperCube_ModelFunctions.PiecewiseModel(n_regions=n_regions,
                                                    n_gaussians=n_lines)
    return Model(maker.model_function)


class ContaminantModel(Model):
    """`model` plus a free multiple of a fixed additive contaminant spectrum.

    The data are explained as M(θ) + a·T, with T a field-wide contaminant (e.g. a
    sky under-subtraction residual: same observed wavelength in every spaxel) and
    a = params['contam_amp']. `eval` / `best_fit` stay the PHYSICAL model M(θ),
    so line rows, maps and the CiK prior see only the astrophysical part; the
    contaminant is absorbed by its own parameter instead of by a line.
    """

    def __init__(self, base, template=None):
        super().__init__(base.func)
        self.contam_template = (template if template is not None
                                else getattr(base, 'contam_template', None))

    def _residual(self, params, data, weights, **kwargs):
        T = self.contam_template
        if T is not None:
            data = data - params['contam_amp'].value * T
        return super()._residual(params, data, weights, **kwargs)


class CikPriorModel(ContaminantModel):
    """`model` with the CiK prior's pseudo-residual appended (CiK_Spec §4.1).

    Same function, same parameters, same `eval`/`best_fit`; only the residual
    the optimizer minimizes gains one element, sqrt(2λ·max(0, lnp_max − ln p)).
    Holds no torch state itself: `prior` does the scoring. A contaminant template
    carried by `base` (ContaminantModel) is kept; the prior scores M(θ) only.
    """

    def __init__(self, base, prior):
        super().__init__(base)
        self.cik_prior = prior

    def _residual(self, params, data, weights, **kwargs):
        diff = super()._residual(params, data, weights, **kwargs)
        return np.concatenate([np.asarray(diff, dtype=float).ravel(),
                               self.cik_prior.residual(self.eval(params, **kwargs))])


def cik_prior_fit(model, y, params, wavelengths, max_nfev, df, weights, scale_covar,
                  sequential, prior):
    """MAP under χ² − 2λ·ln p(M|C): annealed, two starts, lowest objective wins.

    A learned density is clamped at a floor far below its training support, so
    an ordinary noise-fitting solution sits on a FLAT plateau of the prior and a
    local optimizer started there never feels it (gate v0.2, 2026-11-04: the
    closest-to-truth model had the lowest objective in every tested spaxel, yet
    the prior-on fits stopped far from it). So each chain first fits under the
    prior softened by its `anneal` temperatures (largest first), then at the
    prior's own temperature. Chain A starts from the user's model, chain B from
    the ordinary (prior-off) solution. Both end with the same objective, so
    their final χ²+prior values compare directly. Priors without `tempered`
    get a single plain fit.

    Returns (result, off): `off` is the ordinary prior-off fit (None for priors
    without `tempered`), so the caller can say how far the prior moved the answer.
    """
    def plain(p):
        if sequential:
            return staged_fit(model, y, p, wavelengths, max_nfev, df,
                              weights=weights, scale_covar=scale_covar)
        return model.fit(y, p, x=wavelengths, max_nfev=max_nfev,
                         weights=weights, scale_covar=scale_covar)

    # Budgets (2026-11-05, 96-spaxel comparison): annealing passes need not converge
    # tightly, only find the basin. 150/400 evaluations at tol 1e-7 reach the same
    # objective as 512/512 at 1.5e-8 (median J +0.6) in half the time.
    anneal_nfev = int(getattr(prior, 'anneal_nfev', max_nfev))
    final_nfev = int(getattr(prior, 'final_nfev', max_nfev))
    tol = getattr(prior, 'tol', None)
    fit_kws = {} if tol is None else {'ftol': tol, 'xtol': tol}

    def with_prior(p, pr, n=None):
        return CikPriorModel(model, pr).fit(y, p, x=wavelengths, max_nfev=n or final_nfev,
                                            weights=weights, scale_covar=scale_covar,
                                            fit_kws=dict(fit_kws))

    if not hasattr(prior, 'tempered'):
        if sequential:
            return staged_fit(model, y, params, wavelengths, max_nfev, df, weights=weights,
                              scale_covar=scale_covar, polish_model=CikPriorModel(model, prior)), None
        return with_prior(params, prior), None
    anneal = tuple(getattr(prior, 'anneal', ()))
    off = plain(params)
    finals = []
    for start in (params, off.params):
        p = start
        for T in anneal:
            p = with_prior(p, prior.tempered(T), anneal_nfev).params
        finals.append(with_prior(p, prior))
    return min(finals, key=lambda r: r.chisqr if np.isfinite(r.chisqr) else np.inf), off


# ── component pairs / staged fit (sequential core→outflow) ───────────────────
def component_pairs(df):
    """Model-order (1-based) index pairs of two-component lines sharing a rest
    wavelength, ordered narrow-first by σ guess."""
    if 'Rest Wavelength' not in df.columns:
        return []
    groups = {}
    for idx, (_, r) in enumerate(df.iterrows(), start=1):
        rw = _safe_float(r.get('Rest Wavelength'))
        sig = _safe_float(r.get('Sigma_0'))
        if np.isfinite(rw):
            groups.setdefault(round(rw, 4), []).append((idx, sig))
    pairs = []
    for members in groups.values():
        if len(members) == 2:
            members.sort(key=lambda t: (t[1] if np.isfinite(t[1]) else np.inf))
            pairs.append((members[0][0], members[1][0]))
    return pairs


def staged_fit(model, y, params, wavelengths, max_nfev, df,
               weights=None, scale_covar=True, polish_model=None):
    """Sequential core→outflow fit (breaks the narrow/broad degeneracy). Falls
    back to a single joint fit if there are no narrow/broad pairs or on error.
    `weights` / `scale_covar` are passed to every stage so the reported
    uncertainties come from the same likelihood as the final joint polish.

    `polish_model` (CiK prior) replaces `model` in the joint fit and the final
    polish only: the isolated core-only / broad-only stages propose deliberately
    incomplete spectra that a spectrum prior would score as implausible."""
    polish = model if polish_model is None else polish_model
    try:
        pairs = component_pairs(df)
    except Exception:
        pairs = []
    if not pairs:
        return polish.fit(y, params, x=wavelengths, max_nfev=max_nfev,
                          weights=weights, scale_covar=scale_covar)

    try:
        broad_amps = {f'amp{i_b}' for (_i_n, i_b) in pairs}
        cont_prefixes = ('slope', 'intercept', 'polyc', 'knoty')
        orig_vary = {name: p.vary for name, p in params.items()}

        # Stage 1 — core only: suppress free broad amplitudes.
        p1 = params.copy()
        for k in broad_amps:
            if k in p1 and not p1[k].expr:
                p1[k].set(value=0.0, vary=False)
        r1 = model.fit(y, p1, x=wavelengths, max_nfev=max_nfev,
                       weights=weights, scale_covar=scale_covar)

        # Stage 2 — broad on the residual: freeze core + continuum, free broad.
        p2 = r1.params.copy()
        for name, p in p2.items():
            if name in broad_amps:
                if not p.expr:
                    p.set(value=params[name].value, vary=True)
                    if params[name].min is not None:
                        p.min = params[name].min
                    if params[name].max is not None:
                        p.max = params[name].max
            elif name.startswith('offset_vel') or name.startswith('ratio'):
                continue
            elif (name.startswith(('amp', 'cen', 'sigma')) or
                  name.startswith(cont_prefixes)):
                if p.expr is None:
                    p.vary = False
        r2 = model.fit(y, p2, x=wavelengths, max_nfev=max_nfev,
                       weights=weights, scale_covar=scale_covar)

        # Stage 3 — joint polish from the staged solution.
        p3 = r2.params.copy()
        for name, p in p3.items():
            if p.expr is None and name in orig_vary:
                p.vary = orig_vary[name]
        return polish.fit(y, p3, x=wavelengths, max_nfev=max(64, max_nfev // 2),
                          weights=weights, scale_covar=scale_covar)
    except Exception as e:
        print(f"Staged fit fell back to joint fit: {type(e).__name__}: {e}")
        return polish.fit(y, params, x=wavelengths, max_nfev=max_nfev,
                          weights=weights, scale_covar=scale_covar)


# ── calibrated goodness-of-fit metrics ───────────────────────────────────────
def fit_quality_metrics(spectrum, wavelengths, result, flux_scale, df, df_cont):
    """Calibrated, scale-free goodness-of-fit statistics for one spaxel
    (see HyperCube._fit_quality_metrics for the full rationale)."""
    nan = float('nan')
    out = {'qa_noise': nan, 'qa_chisq_cont': nan, 'qa_chisq_core': nan,
           'qa_core_cont_ratio': nan, 'qa_signed_resid_z': nan, 'qa_runs_z': nan}
    try:
        model = np.asarray(result.best_fit, dtype=float) * flux_scale
        lam = np.asarray(wavelengths, dtype=float)
        data = np.asarray(spectrum, dtype=float)
        if model.shape != data.shape or model.shape != lam.shape:
            return out
        resid = data - model
        finite = np.isfinite(resid) & np.isfinite(lam)

        in_fit = np.zeros_like(lam, dtype=bool)
        nreg = len(df_cont)
        for r in range(1, nreg + 1):
            ks, ke = f'x{r}_start', f'x{r}_end'
            if ks in result.params and ke in result.params:
                x0 = float(result.params[ks].value)
                x1 = float(result.params[ke].value)
                in_fit |= (lam >= min(x0, x1)) & (lam <= max(x0, x1))
        if not in_fit.any():
            in_fit = finite.copy()
        in_fit &= finite

        core = np.zeros_like(lam, dtype=bool)
        nlines = len(np.unique(df['Line_ID'])) if 'Line_ID' in df.columns else 0
        for i in range(1, nlines + 1):
            ck, sk = f'cen{i}', f'sigma{i}'
            if ck in result.params and sk in result.params:
                cen = float(result.params[ck].value)
                sig = abs(float(result.params[sk].value))
                if np.isfinite(cen) and np.isfinite(sig) and sig > 0:
                    core |= np.abs(lam - cen) <= 2.5 * sig
                    p_cen = result.params[ck]
                    cen_lo = (float(p_cen.min)
                              if p_cen.min is not None and np.isfinite(float(p_cen.min))
                              else cen)
                    cen_hi = (float(p_cen.max)
                              if p_cen.max is not None and np.isfinite(float(p_cen.max))
                              else cen)
                    p_sig = result.params[sk]
                    sig_lo = (float(p_sig.min)
                              if p_sig.min is not None and np.isfinite(float(p_sig.min))
                              else sig)
                    sig_pad = max(sig, sig_lo) * 2.5
                    core |= (lam >= cen_lo - sig_pad) & (lam <= cen_hi + sig_pad)
        core &= in_fit
        cont = in_fit & ~core

        r_core, r_cont = resid[core], resid[cont]
        n_core, n_cont = r_core.size, r_cont.size
        if n_cont >= 5:
            noise = 1.4826 * np.median(np.abs(r_cont - np.median(r_cont)))
            out['qa_noise'] = float(noise)
            if noise > 0:
                out['qa_chisq_cont'] = float(np.mean(r_cont**2) / noise**2)
                if n_core >= 1:
                    out['qa_chisq_core'] = float(np.mean(r_core**2) / noise**2)
                    out['qa_signed_resid_z'] = float(
                        np.sum(r_core) / (noise * np.sqrt(n_core)))
            mc = np.mean(r_cont**2)
            if n_core >= 1 and mc > 0:
                out['qa_core_cont_ratio'] = float(np.mean(r_core**2) / mc)

        if n_core >= 10:
            signs = np.sign(r_core)
            signs = signs[signs != 0]
            npos = int((signs > 0).sum()); nneg = int((signs < 0).sum())
            ntot = npos + nneg
            if npos > 0 and nneg > 0 and ntot > 1:
                runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
                mu = 2.0 * npos * nneg / ntot + 1.0
                var = (2.0 * npos * nneg * (2.0 * npos * nneg - ntot)
                       / (ntot**2 * (ntot - 1)))
                if var > 0:
                    out['qa_runs_z'] = float((runs - mu) / np.sqrt(var))
    except Exception as e:
        print(f"QA-metrics warning: {type(e).__name__}: {e}")
    return out


# ── measurement errors (weights) ─────────────────────────────────────────────
def fit_windows(params, n_regions):
    """[(x_start, x_end), …] for the continuum regions actually being fitted."""
    wins = []
    for r in range(1, int(n_regions) + 1):
        ks, ke = f'x{r}_start', f'x{r}_end'
        if ks in params and ke in params:
            x0, x1 = float(params[ks].value), float(params[ke].value)
            if np.isfinite(x0) and np.isfinite(x1):
                wins.append((min(x0, x1), max(x0, x1)))
    return wins


def spaxel_noise(spectrum, wavelengths, params, df, df_cont, sigma_in=None,
                 sigma_label=None, min_pix=10):
    """Per-pixel 1σ and fit weights for ONE spaxel.

    `sigma_in` is this spaxel's column of a variance/error cube (already
    converted to 1σ) or None to measure the noise empirically from the line-free
    continuum inside the fit windows.

    Returns (weights, source, median_sigma):
      weights      1/σ inside the fit windows, 0 elsewhere and on bad pixels.
                   The model is identically zero outside the windows
                   (PiecewiseModel), so those pixels carry no information and
                   must not enter χ² — zero-weighting them is what makes the
                   reported uncertainties (and χ²_red) meaningful.
      source       short provenance token for the `noise_source` output column.
      median_sigma median σ over the pixels that were actually used.
    """
    lam = np.asarray(wavelengths, dtype=float)
    wins = fit_windows(params, len(df_cont))
    in_win = np.zeros(lam.shape, dtype=bool)
    for lo, hi in wins:
        in_win |= (lam >= lo) & (lam <= hi)

    source = HyperCube_Noise.SRC_NONE
    sigma = None
    if sigma_in is not None:
        cand = np.asarray(sigma_in, dtype=float)
        if cand.shape == lam.shape and np.isfinite(cand[in_win]).sum() >= min_pix:
            sigma = cand
            source = sigma_label or 'error-cube'

    if sigma is None:
        # Empirical: exclude ±3σ around every line before measuring the noise.
        cens, halfs = [], []
        for i in range(1, len(df) + 1):
            ck, sk = f'cen{i}', f'sigma{i}'
            if ck in params and sk in params:
                cen = float(params[ck].value)
                sig = abs(float(params[sk].value))
                p_sig = params[sk]
                if p_sig.max is not None and np.isfinite(float(p_sig.max)):
                    sig = max(sig, abs(float(p_sig.max)))
                if np.isfinite(cen) and np.isfinite(sig) and sig > 0:
                    cens.append(cen)
                    halfs.append(3.0 * sig)
        sigma, ok = HyperCube_Noise.empirical_sigma(
            spectrum, lam, wins, cens, halfs)
        source = HyperCube_Noise.SRC_EMPIRICAL if ok else HyperCube_Noise.SRC_NONE
        if not ok:
            sigma = None

    if sigma is None:
        return None, HyperCube_Noise.SRC_NONE, np.nan

    good = in_win & np.isfinite(sigma) & (np.asarray(sigma, float) > 0) \
        & np.isfinite(np.asarray(spectrum, dtype=float))
    if good.sum() < min_pix:
        return None, HyperCube_Noise.SRC_NONE, np.nan

    weights = np.zeros(lam.shape, dtype=float)
    weights[good] = 1.0 / np.asarray(sigma, dtype=float)[good]
    return weights, source, float(np.median(np.asarray(sigma, float)[good]))


# ── the per-spaxel full-model fit ────────────────────────────────────────────
def fit_one_spaxel(spectrum, stellar_baseline, wavelengths, params_to_use, model,
                   df, df_cont, z, max_nfev, sequential, spaxel_xy, ra, dec,
                   stellar_kin, sigma_in=None, sigma_label=None, prior=None, contaminant=None):
    """Fit the full spectral model (continuum of any type per region + a Gaussian
    per line) to ONE spaxel and return a list of per-line result-row dicts (or a
    single error row). Mirrors the body of HyperCube.fit_spaxel exactly, but with
    all state passed in.

    spectrum          : raw 1D flux for the spaxel (NaNs allowed).
    stellar_baseline  : array subtracted from spectrum (zeros if no stellar region).
    stellar_kin       : {region_id: {'V','sigma','h3','h4','scale'}} for stellar regions.
    spaxel_xy         : (x, y); ra/dec : sky coords for the result rows.
    sigma_in          : this spaxel's 1σ measurement errors (from a variance /
                        error cube), or None to measure the noise empirically
                        from the line-free continuum inside the fit windows.
    sigma_label       : provenance token for `sigma_in` (written to the output).
    prior             : optional CiK learned prior bound to this spaxel
                        (HyperCube_prior.SpaxelPrior). None — or not ready, or
                        λ = 0 — leaves every code path exactly as before.
    contaminant       : optional fixed additive spectrum T (same units and length
                        as `spectrum`), fitted with a free amplitude `contam_amp`
                        (ContaminantModel). None leaves every code path exactly
                        as before.

    The fit is weighted by 1/σ inside the fit windows and zero-weighted outside
    them, so the reported `*_std` are propagated measurement errors rather than
    residual-scatter estimates. If no noise model can be built at all the fit
    falls back to the unweighted, covariance-rescaled behaviour and says so via
    the `noise_source` column.
    """
    cx, cy = int(spaxel_xy[0]), int(spaxel_xy[1])
    rows = []

    spectrum = np.nan_to_num(np.asarray(spectrum, dtype=float))
    spectrum = spectrum - np.asarray(stellar_baseline, dtype=float)

    # Flux rescaling (keeps the Jacobian non-singular for ~1e-18 fluxes).
    flux_scale = (np.nanpercentile(np.abs(spectrum[spectrum != 0]), 95)
                  if np.any(spectrum != 0) else 1.0)
    if flux_scale == 0 or not np.isfinite(flux_scale):
        flux_scale = 1.0
    spectrum_scaled = spectrum / flux_scale

    params_scaled = params_to_use.copy()
    for pname, param in params_scaled.items():
        if param.expr:
            continue
        if pname.startswith('amp'):
            param.set(value=param.value / flux_scale)
            if param.min is not None:
                param.min = param.min / flux_scale
            if param.max is not None:
                param.max = param.max / flux_scale
        elif pname.startswith('intercept') or pname.startswith('slope'):
            # `slope*` (and the inter-region `slope_int*`/`intercept_int*`) are
            # flux-per-Angstrom and flux, so they scale exactly like the
            # intercept. Only `intercept` was being scaled here, while line
            # ~639 multiplies the fitted *slope* back by flux_scale on the way
            # out — an asymmetry that stayed invisible for as long as every
            # slope started at 0 (0/s == 0). Seeding a real continuum from the
            # data exposed it: the seeded slope entered as if it were already
            # in scaled units, making the model's continuum steeper by
            # flux_scale and driving rchisq_w into the millions.
            param.set(value=param.value / flux_scale)
            if param.min is not None and np.isfinite(param.min):
                param.min = param.min / flux_scale
            if param.max is not None and np.isfinite(param.max):
                param.max = param.max / flux_scale
        elif pname.startswith('knoty'):
            param.set(value=param.value / flux_scale)
            if param.min is not None and np.isfinite(param.min):
                param.min = param.min / flux_scale
            if param.max is not None and np.isfinite(param.max):
                param.max = param.max / flux_scale
        elif pname.startswith('polyc'):
            param.set(value=param.value / flux_scale)
            if param.min is not None and np.isfinite(param.min):
                param.min = param.min / flux_scale
            if param.max is not None and np.isfinite(param.max):
                param.max = param.max / flux_scale

    contam_T = None
    if contaminant is not None:
        contam_T = np.nan_to_num(np.asarray(contaminant, dtype=float)) / flux_scale
        params_scaled.add('contam_amp', value=1.0, min=-3.0, max=3.0)
        model = ContaminantModel(model, contam_T)

    c = C_KMS

    # Measurement errors → fit weights. Weights are in the SCALED flux units the
    # fit works in (σ_scaled = σ/flux_scale ⇒ w_scaled = flux_scale·w).
    try:
        weights, noise_source, noise_median = spaxel_noise(
            spectrum, wavelengths, params_to_use, df, df_cont, sigma_in, sigma_label)
    except Exception as e:
        print(f"Noise estimate failed for spaxel ({cx},{cy}): {type(e).__name__}: {e}")
        weights, noise_source, noise_median = None, HyperCube_Noise.SRC_NONE, np.nan
    n_used = int(np.count_nonzero(weights)) if weights is not None else 0
    weights_scaled = None if weights is None else weights * flux_scale
    # With a real noise model the covariance is already in physical units, so it
    # must NOT be rescaled by χ²_red; without one, keep lmfit's default rescaling
    # (that is the historical behaviour).
    scale_covar = weights_scaled is None

    off_result = None
    use_prior = (prior is not None and getattr(prior, 'ready', False)
                 and getattr(prior, 'lam', 0) > 0 and weights_scaled is not None)
    try:
        if use_prior:
            # CiK single seam (CiK_Spec §4.1): the same model, with one extra
            # pseudo-residual −2λ·ln p(M(θ)|C) appended. Only weighted fits:
            # without a noise model χ² is not in units the prior can balance.
            result, off_result = cik_prior_fit(model, spectrum_scaled, params_scaled, wavelengths,
                                               max_nfev, df, weights_scaled, scale_covar, sequential, prior)
        elif sequential:
            result = staged_fit(model, spectrum_scaled, params_scaled,
                                wavelengths, max_nfev, df,
                                weights=weights_scaled, scale_covar=scale_covar)
        else:
            result = model.fit(spectrum_scaled, params_scaled, x=wavelengths,
                               max_nfev=max_nfev, weights=weights_scaled,
                               scale_covar=scale_covar)

        qa = fit_quality_metrics(spectrum, wavelengths, result, flux_scale, df, df_cont)
        # Reduced χ² over the pixels that were actually weighted. lmfit's own
        # redchi divides by the FULL spectrum length (the model is zero outside
        # the fit windows), so it is not a usable goodness-of-fit on its own.
        rchisq_w = np.nan
        if weights_scaled is not None:
            _dof = n_used - int(result.nvarys)
            # With the prior on, result.chisqr also holds the prior term; the
            # goodness-of-fit is the DATA χ² (the residual minus its last element).
            _chisq = (float(np.sum(np.asarray(result.residual)[:-1] ** 2))
                      if isinstance(result.model, CikPriorModel) else result.chisqr)
            if _dof > 0 and np.isfinite(_chisq):
                rchisq_w = float(_chisq) / _dof
        cik_fields = {}
        if contam_T is not None:
            cik_fields['contam_amp'] = float(result.params['contam_amp'].value)
            cik_fields['contam_amp_std'] = _safe_float(result.params['contam_amp'].stderr)
        if prior is not None and getattr(prior, 'skip_reason', None):
            # Outside the prior's support: the ordinary fit, labelled so maps show it.
            cik_fields.update({'cik_applied': False, 'cik_skip': str(prior.skip_reason),
                          'cik_lambda': 0.0, 'cik_version': str(prior.version),
                          'cik_ood': bool(prior.ood), 'cik_m2': float(getattr(prior, 'm2', np.nan))})
        if isinstance(result.model, CikPriorModel):
            _lp = prior.logp(result.best_fit)
            cik_fields.update({'cik_applied': True, 'cik_logp': _lp, 'cik_lambda': float(prior.lam),
                          'cik_lambda_requested': float(getattr(prior, 'lam_requested', prior.lam)),
                          'cik_version': str(prior.version), 'cik_ood': bool(prior.ood),
                          'cik_m2': float(getattr(prior, 'm2', np.nan))})
            if off_result is not None and weights_scaled is not None:
                # How much the prior's answer costs the DATA, vs the ordinary fit.
                cik_fields['cik_dchi2'] = float(_chisq - off_result.chisqr)

        cont_map = {f"x{i + 1}_start": i + 1 for i in range(len(df_cont))}

        for line_idx, line in enumerate(df.itertuples(), start=1):
            line_id = line.Line_ID
            line_name = line.Line_Name
            rest_wavelength = float(df.loc[df['Line_ID'] == line_id, 'Rest Wavelength'].iloc[0])

            region_id = line.region_ID
            region_index = df_cont[df_cont['region_ID'] == region_id].index[0] + 1

            cont_params = {
                f'cont_region{region_index}_x_start': params_to_use[f'x{region_index}_start'].value,
                f'cont_region{region_index}_x_end': params_to_use[f'x{region_index}_end'].value,
                f'cont_region{region_index}_slope_init': params_to_use[f'slope{region_index}'].init_value,
                f'cont_region{region_index}_slope_fit': result.params[f'slope{region_index}'].value * flux_scale,
                f'cont_region{region_index}_intercept_init': params_to_use[f'intercept{region_index}'].init_value,
                f'cont_region{region_index}_intercept_fit': result.params[f'intercept{region_index}'].value * flux_scale
            }

            _nk = int(params_to_use[f'NK{region_index}'].value) if f'NK{region_index}' in params_to_use else 0
            _np_ = int(params_to_use[f'NP{region_index}'].value) if f'NP{region_index}' in params_to_use else 0
            _mrow = df_cont[df_cont['region_ID'] == region_id]
            _model_ctype = (str(_mrow.iloc[0]['cont_type'])
                            if len(_mrow) and 'cont_type' in df_cont.columns else 'linear')
            if _model_ctype == 'stellar':
                _ctype_out = 'stellar'
                _scache = stellar_kin.get(region_id) or stellar_kin.get(int(region_id)) or {}
                cont_params[f'cont_region{region_index}_stellar_V'] = _safe_float(_scache.get('V'))
                cont_params[f'cont_region{region_index}_stellar_sigma'] = _safe_float(_scache.get('sigma'))
                cont_params[f'cont_region{region_index}_stellar_h3'] = _safe_float(_scache.get('h3'))
                cont_params[f'cont_region{region_index}_stellar_h4'] = _safe_float(_scache.get('h4'))
                cont_params[f'cont_region{region_index}_stellar_scale'] = _safe_float(_scache.get('scale'))
            else:
                _ctype_out = 'poly' if _np_ >= 1 else ('spline' if _nk >= 2 else 'linear')
            cont_params[f'cont_region{region_index}_cont_type'] = _ctype_out
            if _np_ >= 1:
                cont_params[f'cont_region{region_index}_poly_degree'] = _np_ - 1
                cont_params[f'cont_region{region_index}_poly_coef_init'] = [
                    params_to_use[f'polyc{region_index}_{j}'].init_value for j in range(_np_)]
                cont_params[f'cont_region{region_index}_poly_coef_fit'] = [
                    result.params[f'polyc{region_index}_{j}'].value * flux_scale for j in range(_np_)]
            if _nk >= 2:
                cont_params[f'cont_region{region_index}_knots_x'] = [
                    params_to_use[f'knotx{region_index}_{k}'].value for k in range(_nk)]
                cont_params[f'cont_region{region_index}_knots_y_init'] = [
                    params_to_use[f'knoty{region_index}_{k}'].init_value for k in range(_nk)]
                cont_params[f'cont_region{region_index}_knots_y_fit'] = [
                    result.params[f'knoty{region_index}_{k}'].value * flux_scale for k in range(_nk)]

            if region_index < len(df_cont):
                cont_params.update({
                    f'cont_region{region_index}_x_int_start': params_to_use[f'x_int_{region_index}_start'].value,
                    f'cont_region{region_index}_x_int_end': params_to_use[f'x_int_{region_index}_end'].value,
                    # Scaled on the way in with the other flux-unit params, so
                    # it has to come back out the same way.
                    f'cont_region{region_index}_slope_int_init': params_to_use[f'slope_int_{region_index}'].init_value,
                    f'cont_region{region_index}_slope_int_fit': result.params[f'slope_int_{region_index}'].value * flux_scale,
                })

            amp_key = f'amp{line_idx}'
            cen_key = f'cen{line_idx}'
            sigma_key = f'sigma{line_idx}'

            if np.isfinite(rest_wavelength):
                lam_obs0 = rest_wavelength * (z + 1)
                vel_init = c * ((params_to_use[cen_key].init_value / lam_obs0) - 1)
                vel_fit = c * ((result.params[cen_key].value / lam_obs0) - 1)
                # v = c·(λ/λ₀ − 1) ⇒ σ_v = c·σ_λ/λ₀ (exact; λ₀ is a constant).
                _cen_err = result.params[cen_key].stderr
                vel_std = (c * float(_cen_err) / lam_obs0
                           if _cen_err is not None and np.isfinite(_cen_err) else np.nan)
            else:
                vel_init = vel_fit = vel_std = np.nan

            fit_entry = {
                'spaxel_x': cx,
                'spaxel_y': cy,
                'RA': float(ra),
                'Dec': float(dec),
                'region_ID': region_id,
                'LineName': line_name,
                'LineID': line_id,

                'amp_init': params_to_use[amp_key].init_value,
                'amp_fit': result.params[amp_key].value * flux_scale,
                'amp_std': (result.params[amp_key].stderr or 0) * flux_scale,

                'cen_init': params_to_use[cen_key].init_value,
                'cen_fit': result.params[cen_key].value,
                'cen_std': result.params[cen_key].stderr,

                'vel_init': vel_init,
                'vel_fit': vel_fit,
                'vel_std': vel_std,
                'rest_wavelength': rest_wavelength,

                'sigma_init': params_to_use[sigma_key].init_value,
                'sigma_fit': result.params[sigma_key].value,
                'sigma_std': result.params[sigma_key].stderr,

                'BIC': result.bic,
                'rchisq': result.redchi,
                'rchisq_w': rchisq_w,
                'noise_source': noise_source,
                'noise_median': noise_median,
                'noise_npix': n_used,
                'success': result.success
            }

            fit_entry.update(cont_params)
            fit_entry.update(qa)
            fit_entry.update(cik_fields)
            if cik_fields and off_result is not None and np.isfinite(rest_wavelength):
                # Did the PRIOR set this line's velocity? The data barely object to its
                # answer (Δχ² < 4 vs the ordinary fit) yet it differs materially from the
                # ordinary fit's (> max(25 km/s, 0.3 × the line's σ)). Such velocities are
                # prior-inferred: mask or label them on maps — in two-valued contexts
                # (overlapping disks) they err COHERENTLY between neighbours. A heuristic,
                # not a significance test: the 512-evaluation fits rarely carry a
                # covariance. Raw cik_dv / cik_dchi2 are written for re-cutting.
                _v_off = c*(off_result.params[cen_key].value/lam_obs0 - 1)
                _sig_kms = c*float(result.params[sigma_key].value)/lam_obs0
                _dv = vel_fit - _v_off
                fit_entry.update({'cik_vel_off': _v_off, 'cik_dv': _dv,
                                  'cik_prior_driven': bool(cik_fields.get('cik_dchi2', np.inf) < 4.0
                                                           and abs(_dv) > max(25.0, 0.3*_sig_kms))})
            rows.append(fit_entry)

    except Exception as e:
        rows.append({
            'spaxel_x': cx,
            'spaxel_y': cy,
            'fit_success': False,
            'noise_source': noise_source,
            'error': str(e)
        })
        print(f"Fit error for spaxel ({cx},{cy}): {type(e).__name__}: {e}")

    return rows


# ── stellar (pPXF) per-spaxel fit: kinematics + baseline only ────────────────
def fit_stellar_one(spectrum, wavelengths, z, R, prep):
    """Run pPXF for one spaxel/region. Returns (kin, baseline):
      kin      : {'region_ID','V','sigma','h3','h4','scale','chi2'} or None on failure
      baseline : the stellar continuum over `wavelengths` to subtract (zeros on failure)
    The optimal-template cache is intentionally NOT returned (kinematics-only mode);
    overlays recompute it lazily in the main process when a spaxel is viewed."""
    lam = np.asarray(wavelengths, float)
    if hcppxf is None:
        return None, np.zeros_like(lam)
    flux = np.nan_to_num(np.asarray(spectrum, dtype=float))
    try:
        res = hcppxf.fit_stellar(
            flux, wavelengths, z, R, prep['lib'],
            fit_range=prep['fit_range'], mask_centroids=prep['mask'],
            moments=prep['moments'], degree=-1, mdegree=10,
            sigma_guess=150.0, velscale=prep['velscale'])
    except Exception:
        return None, np.zeros_like(lam)

    cache = res['cache']
    x1, x2 = float(prep['fit_range'][0]), float(prep['fit_range'][1])
    try:
        y = hcppxf.eval_stellar_baseline(
            cache, res['V'], res['sigma'], res['h3'], res['h4'], res['scale'], lam)
        baseline = np.nan_to_num(np.asarray(y, dtype=float))
        mask = (lam >= x1) & (lam <= x2)
        baseline = np.where(mask, baseline, 0.0)
    except Exception:
        baseline = np.zeros_like(lam)

    kin = {'region_ID': int(prep['rid']), 'V': res['V'], 'sigma': res['sigma'],
           'h3': res['h3'], 'h4': res['h4'], 'scale': res['scale'],
           'chi2': res['chi2']}
    return kin, baseline


# ── multiprocessing worker (spawn-safe; lives here so workers never import the
#    Qt GUI module) ─────────────────────────────────────────────────────────
_W = {}  # per-worker context, populated by _worker_init


def _worker_init(ctx):
    """ProcessPool initializer: runs once per worker. Attaches the shared-memory
    cube, rebuilds the model + params + stellar prep, and pins BLAS to 1 thread
    so N workers don't oversubscribe the cores."""
    for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
               'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[_v] = '1'

    shm = shared_memory.SharedMemory(name=ctx['shm_name'])
    cube = np.ndarray(ctx['shape'], dtype=np.dtype(ctx['dtype']), buffer=shm.buf)

    # Optional 1σ measurement-error cube, shared the same read-only way.
    err_shm, err_cube = None, None
    if ctx.get('err_shm_name'):
        try:
            err_shm = shared_memory.SharedMemory(name=ctx['err_shm_name'])
            err_cube = np.ndarray(ctx['err_shape'], dtype=np.dtype(ctx['err_dtype']),
                                  buffer=err_shm.buf)
        except Exception as e:
            print(f"worker could not attach the error cube: {type(e).__name__}: {e}")
            err_shm, err_cube = None, None

    params = Parameters()
    params.loads(ctx['params_dumps'])
    model = build_model(ctx['n_regions'], ctx['n_lines'])

    # Prepare a stellar template library per region spec (once per worker).
    preps = []
    if hcppxf is not None and ctx.get('stellar_specs'):
        wl, z, R = ctx['wavelengths'], ctx['z'], ctx['R']
        for spec in ctx['stellar_specs']:
            try:
                velscale, lam_rest = hcppxf.galaxy_velscale(wl, z, spec['fit_range'])
                lib = hcppxf.TemplateLibrary(spec['library']).load()
                lib.prepare(velscale, R, lam_rest)
                preps.append(dict(rid=spec['rid'], lib=lib, velscale=velscale,
                                  mask=ctx['stellar_mask'], moments=spec['moments'],
                                  fit_range=spec['fit_range'], library=spec['library']))
            except Exception as e:
                print(f"worker stellar prep failed ({spec.get('library')}): {e}")

    prior_spec = ctx.get('prior_spec')
    if prior_spec is not None:
        import HyperCube_prior  # torch enters the worker only when the prior is on
        HyperCube_prior.load_bundle(prior_spec['bundle'], self_test=False)

    _W.update(shm=shm, cube=cube, params=params, model=model, df=ctx['df'],
              df_cont=ctx['df_cont'], wavelengths=ctx['wavelengths'], z=ctx['z'],
              R=ctx['R'], sequential=ctx['sequential'], max_nfev=ctx['max_nfev'],
              preps=preps, err_shm=err_shm, err_cube=err_cube, contaminant=ctx.get('contaminant'),
              sigma_label=ctx.get('sigma_label'), prior_spec=prior_spec)


def _worker_fit_one(task):
    """Fit one spaxel in a worker. task = (i, j, ra, dec[, seed_v_kms]). Returns
    (line_rows, stellar_rows) — both small, picklable lists of dicts."""
    i, j, ra, dec = task[:4]
    params = _W['params']
    if len(task) > 4 and np.isfinite(task[4]) and task[4] != 0.0:
        params = shift_line_centroids(params, task[4])
    wl = _W['wavelengths']
    flux = np.nan_to_num(_W['cube'][:, j, i].astype(float))
    err_cube = _W.get('err_cube')
    sigma_in = None if err_cube is None else np.asarray(err_cube[:, j, i], dtype=float)

    stellar_baseline = np.zeros_like(wl, dtype=float)
    stellar_kin, stellar_rows = {}, []
    for prep in _W['preps']:
        kin, base = fit_stellar_one(flux, wl, _W['z'], _W['R'], prep)
        if kin is not None:
            stellar_baseline = stellar_baseline + base
            stellar_kin[kin['region_ID']] = kin
            row = {
                'spaxel_x': i, 'spaxel_y': j, 'region_ID': kin['region_ID'],
                'RA': float(ra), 'Dec': float(dec),
                'stellar_V': kin['V'], 'stellar_sigma': kin['sigma'],
                'stellar_h3': kin['h3'], 'stellar_h4': kin['h4'],
                'stellar_scale': kin['scale'], 'stellar_chi2': kin['chi2'],
                'success': True}
            # The baseline this fit subtracted, over its region only (float32,
            # ~6 kB): lets the GUI draw a spaxel's stellar continuum without
            # re-running pPXF. run_pool strips it unless asked to keep it.
            idx = np.flatnonzero((wl >= prep['fit_range'][0]) & (wl <= prep['fit_range'][1]))
            if idx.size:
                row[STELLAR_BASELINE_KEY] = (int(idx[0]), base[idx[0]:idx[-1] + 1].astype(np.float32))
            stellar_rows.append(row)

    prior = None
    if _W.get('prior_spec') is not None:
        import HyperCube_prior
        prior = HyperCube_prior.spaxel_prior(_W['prior_spec'], i, j)
    line_rows = fit_one_spaxel(
        flux, stellar_baseline, wl, params, _W['model'], _W['df'],
        _W['df_cont'], _W['z'], _W['max_nfev'], _W['sequential'], (i, j),
        ra, dec, stellar_kin, sigma_in, _W.get('sigma_label'), prior=prior,
        contaminant=_W.get('contaminant'))
    return line_rows, stellar_rows
