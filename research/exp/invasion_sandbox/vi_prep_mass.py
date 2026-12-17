"""vi_prep_mass.py (12-04): build the SMC/VI whitening reference file (smc_mass.npz) for a new model WITHOUT running the SMC.

Runs laplace_fit_smc_pws9.run_smc unchanged, so the reference point, eigendecomposition and calibration are produced by exactly
the code the SMC prep uses (SMC_REF_MODE L-BFGS re-optimisation from --init -> Hessian -> eigh -> per-direction calibration cal_s
with SMC_FLOOR), and stops at the first statement after the calibration is saved: SMC_MIX_MASS is set to a sentinel path, and the
FileNotFoundError raised when pws9 tries to load it ends that call. No particles, no stages, no workers.

Hessian (VI_PREP_HESS):
  fd  (default, 12-04): pws9's forward-over-reverse HVP Hessian runs out of A100 memory on the LGz model (tried to allocate 28.8 GiB
      on top of the model; lgz_prep 08:46). Three phases instead:
        1. run_smc with SMC_TEST_IDENTITY_HESS=1, SMC_CAL=0: the L-BFGS reference point is computed and SAVED (H = I placeholder);
        2. here: H = central differences of reverse-mode gradients of the same target (pws9 build_target potential_b, same reduced
           parts), column i = (g(x0 + h_i e_i) - g(x0 - h_i e_i)) / (2 h_i), h_i = VI_PREP_FD_H (1e-4) x max(1, |x0_i|),
           symmetrised; columns checkpointed (hess_fd_partial.npz) so a requeued run resumes; eig_* of the placeholder dropped;
        3. run_smc again on the saved file (resume path: x0, H from the file) -> eigh, negative-eigenvalue check, calibration.
  hvp: the original single call (pws9's own Hessian).
Resumable at every phase. VI_PREP_COPY (optional) = path the finished file is copied to.
Test-only knobs (mark the file STUB_NOT_FOR_USE): SMC_CAL=0, SMC_TEST_IDENTITY_HESS=1 (hvp mode), VI_PREP_FD_NCOL=k (only the first
k FD columns, identity elsewhere).
"""
import json, os, sys, shutil, time, gc
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import laplace_fit_smc_pws9 as S
L = S.L
SENTINEL = '/nonexistent/__vi_prep_mass_stop__.npz'


def _run_to_sentinel(a, parts, coords, x0, jax, jnp, info, sig_cfg, t0):
    try:
        S.run_smc(a, parts, coords, x0, jax, jnp, info, sig_cfg, t0)
    except FileNotFoundError as e:
        if SENTINEL not in str(e):
            raise
    else:
        raise SystemExit('vi_prep_mass: run_smc returned without reaching the SMC_MIX_MASS load (unexpected)')
    jax.clear_caches(); gc.collect()


def _fd_hessian(a, parts, coords, x0, jax, jnp, mpath, out):
    z = dict(np.load(mpath)); xr = np.asarray(z['x0'], np.float64); n = xr.size
    parts_r, xi = S._maybe_reduce(a, parts, coords, x0, jnp)
    if np.asarray(xi).size != n:
        raise SystemExit(f'vi_prep_mass: reduced init has {np.asarray(xi).size} coordinates, the saved reference {n}')
    tg = S.build_target(a, parts_r, coords, jax, jnp)
    vg = jax.jit(jax.value_and_grad(tg['potential_b']))
    hrel = float(os.environ.get('VI_PREP_FD_H', 1e-4)); hs = hrel * np.maximum(1.0, np.abs(xr))
    ncol = int(os.environ.get('VI_PREP_FD_NCOL', n) or n)
    ppath = os.path.join(out, 'hess_fd_partial.npz'); cols = np.full((n, n), np.nan); done = 0
    if os.path.exists(ppath):
        p = np.load(ppath)
        if np.allclose(p['x0'], xr) and np.allclose(p['hs'], hs):
            cols = np.array(p['cols']); done = int(p['done'])
    g = lambda x: np.asarray(vg(jnp.asarray(x), tg['big'])[1], np.float64)
    th = time.time(); g0 = g(xr)
    for i in range(done, n):
        if i < ncol:
            e = np.zeros(n); e[i] = hs[i]
            cols[:, i] = (g(xr + e) - g(xr - e)) / (2 * hs[i])
        else:
            cols[:, i] = np.eye(n)[:, i]
        if not np.all(np.isfinite(cols[:, i])):
            raise SystemExit(f'vi_prep_mass: non-finite FD Hessian column {i}')
        if (i + 1) % 25 == 0 or i + 1 == n:
            np.savez_compressed(ppath, cols=cols, done=i + 1, x0=xr, hs=hs)
            print(json.dumps(dict(stage='vi_prep_fd_cols', done=i + 1, n=n, sec=round(time.time() - th))), flush=True)
    H = .5 * (cols + cols.T); asym = float(np.linalg.norm(cols - cols.T) / np.linalg.norm(H))
    for k in ('eig_V', 'eig_ev', 'cal_s'):
        z.pop(k, None)
    z.update(H=H, hess_method=np.asarray('fd_central_grad'), hess_fd_hrel=np.asarray(hrel), hess_fd_asym=np.asarray(asym),
             hess_fd_ncol=np.asarray(ncol), hess_fd_gnorm0=np.asarray(float(np.linalg.norm(g0))))
    np.savez_compressed(mpath, **z)
    print(json.dumps(dict(stage='vi_prep_fd_hessian', n=n, ncol=ncol, hrel=hrel, rel_asym=asym, grad_norm_at_x0=float(np.linalg.norm(g0)),
                          diag_min=float(np.diag(H).min()), diag_max=float(np.diag(H).max()), sec=round(time.time() - th))), flush=True)
    del vg; jax.clear_caches(); gc.collect()


def run_prep(a, parts, coords, x0, jax, jnp, info, sig_cfg, t0):
    if os.environ.get('SMC_REF_MODE') != '1':
        raise SystemExit('REFUSE: set SMC_REF_MODE=1 (the VI reference file convention: x0_init + re-optimised x0)')
    for k in ('SMC_WORKER_GPUS', 'SMC_REMOTE_WORKERS'):
        os.environ.pop(k, None)
    os.environ['SMC_W'] = '1'; os.environ['SMC_MIX_MASS'] = SENTINEL
    mode = os.environ.get('VI_PREP_HESS', 'fd'); cal_user = os.environ.get('SMC_CAL', '1')
    stub = cal_user != '1' or os.environ.get('SMC_TEST_IDENTITY_HESS') == '1' or bool(os.environ.get('VI_PREP_FD_NCOL'))
    out = os.environ.get('SMC_DIR', str(a.out)); mpath = os.path.join(out, 'smc_mass.npz')
    if mode == 'hvp':
        _run_to_sentinel(a, parts, coords, x0, jax, jnp, info, sig_cfg, t0)
    elif mode == 'fd':
        z = dict(np.load(mpath)) if os.path.exists(mpath) else None
        if z is None:                                                  # phase 1: reference point (placeholder H = I, no calibration)
            os.environ['SMC_TEST_IDENTITY_HESS'] = '1'; os.environ['SMC_CAL'] = '0'
            _run_to_sentinel(a, parts, coords, x0, jax, jnp, info, sig_cfg, t0)
            os.environ.pop('SMC_TEST_IDENTITY_HESS', None); os.environ['SMC_CAL'] = cal_user
            z = dict(np.load(mpath))
        if str(z.get('hess_method', '')) != 'fd_central_grad':        # phase 2
            if 'cal_s' in z:
                raise SystemExit('vi_prep_mass: saved file already calibrated without an FD Hessian (mixed modes); remove it')
            _fd_hessian(a, parts, coords, x0, jax, jnp, mpath, out)
        os.environ['SMC_CAL'] = cal_user
        if 'cal_s' not in np.load(mpath).files:                        # phase 3: eigh + calibration by pws9 (resume path)
            _run_to_sentinel(a, parts, coords, x0, jax, jnp, info, sig_cfg, t0)
    else:
        raise SystemExit(f'VI_PREP_HESS={mode}?')
    if stub and 'cal_s' not in np.load(mpath).files:
        zz = dict(np.load(mpath)); zz['cal_s'] = np.ones(len(zz['eig_ev'])); np.savez_compressed(mpath, **zz)
    z = np.load(mpath)
    need = ('x0_init', 'x0', 'names', 'eig_ev', 'eig_V', 'cal_s', 'ref_U', 'H')
    miss = [k for k in need if k not in z.files]
    if miss:
        raise SystemExit(f'vi_prep_mass: {mpath} lacks {miss}')
    ev = np.asarray(z['eig_ev']); FLOOR = float(os.environ.get('SMC_FLOOR', 1.0)); evc = np.maximum(np.abs(ev), FLOOR)
    row = dict(stage='vi_prep_done', STUB_NOT_FOR_USE=stub, hess=str(z['hess_method']) if 'hess_method' in z.files else 'hvp',
               mass=mpath, n=int(ev.size), n_names=int(len(z['names'])), eig_min=float(ev[0]), eig_max=float(ev[-1]),
               n_negative=int((ev < 0).sum()), n_floored=int((np.abs(ev) < FLOOR).sum()), cond_raw=float(np.abs(ev).max() / max(np.abs(ev).min(), 1e-300)),
               cond_floored=float(evc.max() / evc.min()), ref_U_init=float(z['ref_U_init']), ref_U=float(z['ref_U']),
               ref_converged=bool(z['ref_converged']), ref_nit=int(z['ref_nit']), ref_gmax=float(z['ref_gmax']),
               x_move_absmax=float(np.abs(np.asarray(z['x0']) - np.asarray(z['x0_init'])).max()),
               cal_n_shrunk=int((np.asarray(z['cal_s']) < 1).sum()), cal_min=float(np.asarray(z['cal_s']).min()),
               fd_rel_asym=float(z['hess_fd_asym']) if 'hess_fd_asym' in z.files else None)
    if os.environ.get('VI_PREP_COPY') and not stub:
        shutil.copyfile(mpath, os.environ['VI_PREP_COPY']); row['copied_to'] = os.environ['VI_PREP_COPY']
    open(os.path.join(out, 'vi_prep.json'), 'w').write(json.dumps(row, indent=1))
    print(json.dumps(row), flush=True)


L.run_hmc = run_prep
if __name__ == '__main__':
    sys.argv = ['laplace_fit_diag.py'] + sys.argv[1:]
    L.main()
