"""Serial fitting workload for profiling (rust-anything / fast-anything / cProfile).

Runs hypercube_batch exactly as the CLI does, but replaces the process pool with
an in-process loop over the first N gated spaxels, so a profiler sees the fits.

    python bench_fit_serial.py TEMPLATE MANIFEST OUTDIR [N]
"""
import os
import sys
import time

import numpy as np

import HyperCube_fit as HF

N = int(sys.argv[4]) if len(sys.argv) > 4 else 300


def serial_pool(cube, wavelengths, params, df, df_cont, z, R, gated, radec, n_workers,
                err_cube=None, sigma_label=None, sequential=False, max_nfev=512,
                stellar_specs=(), stellar_mask=None, progress_cb=None, is_cancelled=None,
                seed_vel=None, prior_spec=None):
    from multiprocessing import shared_memory
    cube = np.ascontiguousarray(cube)
    shm = shared_memory.SharedMemory(create=True, size=int(cube.nbytes))
    np.ndarray(cube.shape, dtype=cube.dtype, buffer=shm.buf)[:] = cube[:]
    err_ctx, err_shm = {}, None
    if err_cube is not None and err_cube.shape == cube.shape:
        err = np.ascontiguousarray(err_cube, dtype=np.float32)
        err_shm = shared_memory.SharedMemory(create=True, size=int(err.nbytes))
        np.ndarray(err.shape, dtype=err.dtype, buffer=err_shm.buf)[:] = err[:]
        err_ctx = dict(err_shm_name=err_shm.name, err_shape=tuple(err.shape),
                       err_dtype=str(err.dtype), sigma_label=sigma_label)
    ctx = dict(shm_name=shm.name, shape=tuple(cube.shape), dtype=str(cube.dtype),
               wavelengths=np.asarray(wavelengths, float), params_dumps=params.dumps(),
               n_regions=len(df_cont), n_lines=len(np.unique(df['Line_ID'])),
               df=df, df_cont=df_cont, z=z, R=R, sequential=bool(sequential),
               max_nfev=int(max_nfev), stellar_specs=list(stellar_specs),
               stellar_mask=stellar_mask, prior_spec=prior_spec, **err_ctx)
    ras, decs = radec
    HF._worker_init(ctx)
    rows, srows = [], []
    t = time.perf_counter()
    for k in range(min(N, len(gated))):
        r, s = HF._worker_fit_one((int(gated[k][0]), int(gated[k][1]), float(ras[k]), float(decs[k])))
        for _s in s:
            _s.pop(HF.STELLAR_BASELINE_KEY, None)   # as run_pool does by default
        rows += r; srows += s
    print(f"serial: {min(N, len(gated))} spaxels in {time.perf_counter() - t:.1f} s")
    for m in (shm, err_shm):
        if m is not None:
            m.close(); m.unlink()
    return rows, srows


HF.run_pool = serial_pool
import hypercube_batch  # noqa: E402  (after the patch: it does `HF.run_pool(...)`)

sys.argv = ["hypercube_batch", "--template", sys.argv[1], "--manifest", sys.argv[2],
            "--out", sys.argv[3], "--cores", "1"]
hypercube_batch.main()
