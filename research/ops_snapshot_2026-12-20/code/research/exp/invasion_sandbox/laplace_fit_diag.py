"""Joint MAP with the BBS observer x route effects MARGINALISED by a per-route Laplace approximation (ROUTEMARG).

Why: the route effects (19,127 observer_route_eps, ZeroSumNormal(1) x pinned sigma_u) are a flat ridge at the joint mode
-- starts within 8-9 objective units differ by up to ~765 marginal held-out NLL and their route SD ranges .63-1.13
(CAND multistarts, SANDBOX_INVASION_SHAPE 2026-11-05), and sigma_u cannot be estimated at a joint mode (age_priors
observer_log_offset docstring). Each route effect enters ONLY its own rows' NB means and nothing feeds back into the
dynamics, so the route block of the Hessian is DIAGONAL: the Laplace marginal (TMB / glmmTMB style) is exact in
structure and cheap. Per route r, with e ~ N(0,1), u = sigma e:
    -log p(y_r | theta, sigma) ~= -[sum_i w_i l_i(eta_i + sigma e*) - e*^2/2] + 1/2 log(1 + sigma^2 H_r),
e* the route's conditional mode (30 step-clipped Newton steps from 0, unrolled so the gradient is exact as they converge),
H_r = -sum_i w_i l_i''. l_i is the model's own NB2 row log-likelihood, including conc_density_power (phi depends on mu).
The route effects then leave the optimizer's coordinates entirely and sigma becomes ONE free coordinate (log sigma,
HalfNormal(sigma_prior_scale) prior from the overlay, no Jacobian, as the rest of the objective).
Everything else is Codex's posterior objective (newton_fit.py / local_joint_fit.py --objective posterior).
best_params.npz stores observer_route_eps = e* * sigma_hat / sigma_cfg so that the model's sigma_cfg * eps equals the fitted
conditional effect (readouts reproduce it), plus laplace_route_sigma = sigma_hat (marginal_heldout.py reads it).
Run through the takeover runner like newton_fit.py.
"""
import argparse, json, os, sys, time
_CONC_MU0 = os.environ.get('HOUFIN_CONC_AT_MU0') == '1'   # 11-23 (patch_concmu0.py)
import os as _os_sk
_SMOOTH_KINKS = _os_sk.environ.get('HOUFIN_SMOOTH_KINKS') == '1'   # 11-23 patch_smooth.py
_BRAKE_TAU = float(_os_sk.environ.get('HOUFIN_BRAKE_TAU', '.01'))
def _sk_floor(x, f):
    import jax.numpy as _jsk
    return (x ** 4 + f ** 4) ** 0.25 if _SMOOTH_KINKS else _jsk.maximum(x, f)
def _sk_pos(x):
    import jax as _jx
    return _BRAKE_TAU * _jx.nn.softplus(x / _BRAKE_TAU) if _SMOOTH_KINKS else _jx.numpy.maximum(x, 0.0)
from pathlib import Path
import numpy as np


def _tr_subproblem(gt, lam, delta):
    """Exact trust-region step in the eigenbasis: minimise gt.q + 1/2 sum lam q^2 subject to |q| <= delta. Returns (q, mu, hard)."""
    lmin = float(lam[0]); scale = max(1., float(np.abs(lam).max()))
    if lmin > 0:
        q = -gt / lam
        if np.linalg.norm(q) <= delta:
            return q, 0., False
    lo = max(0., -lmin)
    nrm = lambda mu: float(np.linalg.norm(gt / (lam + mu)))
    eps = 1e-12 * scale
    if nrm(lo + eps) < delta:   # hard case: the gradient has (almost) no weight on the lowest eigenvector(s)
        d = lam + lo; keep = np.abs(d) > eps
        q = np.where(keep, -gt / np.where(keep, d, 1.), 0.)
        tau = np.sqrt(max(delta ** 2 - float(q @ q), 0.)); q[0] += tau
        return q, lo, True
    a_, b_ = lo + eps, lo + float(np.linalg.norm(gt)) / delta + eps
    for _ in range(200):        # |q(mu)| decreases monotonically on (lo, inf): bisect (geometric) for |q| = delta
        m_ = np.sqrt(a_ * b_) if a_ > 0 else .5 * (a_ + b_)
        if nrm(m_) > delta:
            a_ = m_
        else:
            b_ = m_
        if b_ - a_ <= 1e-13 * b_:
            break
    return -gt / (lam + b_), b_, False


def run_newton(a, fun, best, n, parts, E, jax, jnp, save, trace_f, t0):
    """Trust-region Newton with the exact (dense) Hessian (--newton_tr; 2026-11-10, after the v2-stall diagnosis: one direction
    with curvature 1e14-1e15 makes L-BFGS crawl or stop on relative reduction). The Hessian is built from forward-over-reverse
    HVP columns of the objective L-BFGS uses (incl. every nuisance block), symmetrised and eigen-decomposed; the step solves the
    trust-region subproblem exactly (Moré-Sorensen in the eigenbasis; indefinite H and the hard case handled). Stops on the
    Newton decrement 1/2 g^T H^-1 g < --newton_tol (H positive definite), |g| < --newton_gtol, --maxiter Newton iterations, or a
    collapsed trust region. fun / best / n / save are the fit's own (best_params checkpointed every iteration)."""
    from types import SimpleNamespace
    gf = jax.grad(lambda x: parts(x, E['e'])[0])
    hvp1 = jax.jit(lambda x, v: jax.jvp(gf, (x,), (v,))[1])
    hb = int(max(1, a.newton_hbatch))
    hvpb = jax.jit(jax.vmap(lambda x, v: jax.jvp(gf, (x,), (v,))[1], in_axes=(None, 0))) if hb > 1 else None

    def hessian(x):
        m = x.size; I = np.eye(m); xj = jnp.asarray(x)
        if hvpb is None:
            rows = [np.asarray(hvp1(xj, jnp.asarray(I[i])), np.float64) for i in range(m)]
        else:
            rows = []
            for s0 in range(0, m, hb):
                Bk = I[s0:s0 + hb]; k = Bk.shape[0]
                if k < hb:
                    Bk = np.vstack([Bk, np.zeros((hb - k, m))])
                rows.extend(list(np.asarray(hvpb(xj, jnp.asarray(Bk)), np.float64)[:k]))
        Hm = np.stack(rows, 0)
        return .5 * (Hm + Hm.T)

    x = np.array(best['x'], np.float64); f = float(best['objective'])
    f_chk, g = fun(x); g = np.asarray(g, np.float64)
    delta = float(a.newton_radius); msg = 'maxiter'; ok = False
    for it in range(a.maxiter):
        th = time.time(); H = hessian(x); hsec = time.time() - th
        if not np.isfinite(H).all():
            msg = 'non-finite Hessian'; break
        lam, V = np.linalg.eigh(H); gt = V.T @ g; gn = float(np.linalg.norm(g))
        dec = float(.5 * np.sum(gt ** 2 / lam)) if lam[0] > 0 else float('nan')
        head = dict(stage='newton_iter', iteration=it, objective=f, grad_l2=gn, grad_max=float(np.abs(g).max()), decrement=dec,
                    radius=delta, eig_min=float(lam[0]), eig_max=float(lam[-1]), n_negative=int((lam < 0).sum()), hess_sec=round(hsec, 1),
                    sec=round(time.time() - t0, 1))
        print(json.dumps(head), flush=True)
        if (lam[0] > 0 and dec < a.newton_tol) or gn < a.newton_gtol:
            msg = f'CONVERGED: decrement {dec:.3g} < {a.newton_tol} or |g| {gn:.3g} < {a.newton_gtol}'; ok = True; break
        acc = None
        for k in range(a.newton_inner):
            q, mu, hard = _tr_subproblem(gt, lam, delta)
            pred = -float(gt @ q + .5 * np.sum(lam * q ** 2)); step = V @ q; sn = float(np.linalg.norm(step))
            f1, g1 = fun(x + step)
            rho = (f - f1) / pred if (pred > 0 and np.isfinite(f1)) else -np.inf
            if rho < .25:
                delta = .25 * sn
            elif rho > .75 and sn >= .99 * delta:
                delta = min(2. * delta, a.newton_radius_max)
            if rho > 1e-4 and f1 < f:
                acc = dict(step_norm=sn, rho=rho, pred=pred, actual=f - f1, mu=mu, hard=hard, shrinks=k)
                x, f, g = x + step, float(f1), np.asarray(g1, np.float64)
                break
            print(json.dumps(dict(stage='newton_reject', iteration=it, shrink=k, step_norm=sn, pred=pred,
                                  actual=(f - f1) if np.isfinite(f1) else None, rho=rho if np.isfinite(rho) else None, new_radius=delta)), flush=True)
            if delta < 1e-14:
                break
        n['it'] += 1
        d, e = save(best['x'])
        row = dict(head, **(acc or {}), accepted=acc is not None, f_evals=n['f'],
                   **{kk: float(vv) for kk, vv in d.items() if kk not in head})
        trace_f.write(json.dumps(row) + '\n'); trace_f.flush()
        print(json.dumps(dict(stage='newton_step', iteration=it, accepted=acc is not None, objective=f, **(acc or {}), radius=delta)), flush=True)
        if acc is None:
            msg = 'trust region collapsed (no decrease within --newton_inner shrinks)'; break
    return SimpleNamespace(message=f'NEWTON-TR: {msg}', success=ok)


def run_precond(a, fun, callback, best, n, x0, parts, E, vg, jax, jnp, minimize, t0):
    """Preconditioned L-BFGS restarts (--precond_stiff / --precond_full; 2026-11-10 v2-stall diagnosis).

    Each cycle starts at xc (the best point so far) and runs L-BFGS-B on y with x = xc + P y (P symmetric), so the
    optimizer sees the gradient P g. P is rebuilt at every cycle start:
      rank-1 (--precond_stiff): v = g / |g|, c = v^T H v (one HVP), P = I + (1/sqrt(c) - 1) v v^T;
      full   (--precond_full):  H from n HVPs, P = V diag(max(|lambda|, floor))^-1/2 V^T.
    fun / callback / best / n are the fit's own (best and the trace stay in x coordinates). Stops when a cycle gains
    < --precond_tol, after --precond_cycles cycles, or at --maxiter total iterations. Returns the last cycle's result."""
    gf = jax.grad(lambda x: parts(x, E['e'])[0])
    hvp = jax.jit(lambda x, v: jax.jvp(gf, (x,), (v,))[1])
    res = None
    for cyc in range(a.precond_cycles):
        left = a.maxiter - n['it']
        if left <= 0:
            break
        xc = np.array(best['x'] if 'x' in best else x0, np.float64)
        f_start = best['objective'] if 'x' in best else float('inf')
        g0 = np.asarray(vg(jnp.asarray(xc))[1], np.float64)
        if not np.isfinite(g0).all():
            print(json.dumps(dict(stage='precond_abort', cycle=cyc, reason='non-finite gradient at cycle start')), flush=True)
            break
        if a.precond_full:
            I = np.eye(xc.size); xj = jnp.asarray(xc)
            Hm = np.stack([np.asarray(hvp(xj, jnp.asarray(I[i])), np.float64) for i in range(xc.size)], 1); Hm = .5 * (Hm + Hm.T)
            ev, V = np.linalg.eigh(Hm)
            W = (V * (1. / np.sqrt(np.maximum(np.abs(ev), a.precond_floor)))) @ V.T
            Pm = lambda z, W=W: W @ z
            desc = dict(kind='full', eig_max=float(ev[-1]), eig_min=float(ev[0]), n_negative=int((ev < 0).sum()))
        else:
            v = g0 / max(np.linalg.norm(g0), 1e-300)
            c = float(np.asarray(hvp(jnp.asarray(xc), jnp.asarray(v)), np.float64) @ v)
            kap = float(np.sqrt(max(c, 1.)))
            Pm = lambda z, v=v, kap=kap: z + (1. / kap - 1.) * v * float(v @ z)
            desc = dict(kind='rank1', curvature=c, kappa=kap)

        def fun_y(yv, xc=xc, Pm=Pm):
            v_, g_ = fun(xc + Pm(np.asarray(yv, np.float64)))
            return v_, Pm(g_)
        print(json.dumps(dict(stage='precond_cycle', cycle=cyc, objective=f_start, grad_l2=float(np.linalg.norm(g0)),
                              iterations_so_far=n['it'], sec=round(time.time() - t0, 1), **desc)), flush=True)
        res = minimize(fun_y, np.zeros_like(xc), jac=True, method='L-BFGS-B', callback=callback,
                       options=dict(maxiter=min(a.precond_every, left), maxcor=a.maxcor, maxls=40, ftol=1e-12, gtol=1e-4))
        gain = f_start - best['objective']
        print(json.dumps(dict(stage='precond_cycle_end', cycle=cyc, objective=best['objective'], gain=gain, message=str(res.message),
                              iterations_so_far=n['it'], sec=round(time.time() - t0, 1))), flush=True)
        if np.isfinite(f_start) and gain < a.precond_tol:
            break
    if res is None:
        from types import SimpleNamespace
        res = SimpleNamespace(message='precond: no cycle run', success=False)
    return res


def run_hmc(a, parts, coords, x0, jax, jnp, info, sig_cfg, t0):
    """NUTS on the embedded-Laplace posterior (HMC-READY, 2026-11-05).

    Target in the optimizer's unconstrained coordinates u: log p(u) = -objective(u) + log|d constrain/du| + log sigma
    (the MAP objective omits Jacobians; sigma = exp(log sigma)). The 19,127 route effects stay integrated out by the per-route
    Laplace approximation (exact in structure; Stan's "embedded Laplace"). Dense mass matrix initialised from the
    eigen-clipped inverse Hessian at the mode (HESS: one stiff direction at 2e6, the shared habitat field + survival
    intercepts, which a diagonal mass cannot fix), then adapted in warmup. Samples saved every --hmc_segment draws.
    """
    import time as _t
    from numpyro.infer import MCMC, NUTS
    if a.route_mean or a.fix_sigma:
        raise SystemExit('--hmc supports the free-sigma, no-route-mean candidate only')

    nc = int(np.asarray(coords.x0).size)   # x = [model coords (nc), log sigma, then unconstrained extra blocks (CBC counts, BBL...)]

    def potential(x):
        xs, lsg = x[:nc], x[nc]
        return parts(x)[0] - coords.log_jacobian(xs) - lsg
    pot = jax.jit(potential)
    gfun = jax.grad(potential)
    hvp1 = jax.jit(lambda x, v: jax.jvp(gfun, (x,), (v,))[1])
    xj = jnp.asarray(x0); I = np.eye(x0.size)
    _rm = Path(a.hmc_resume).parent / 'hmc_init_mass.npz' if a.hmc_resume else None
    if _rm is not None and _rm.exists():
        # --hmc_resume (2026-11-10, 2nd TACC crash): reuse the run's own mass Hessian -- exact (the pickled state lives in the
        # whitened coordinates of THIS Minv) and saves the Hessian compile + 231 HVPs, keeping host RAM for the sample compile.
        _z = np.load(_rm); H = np.asarray(_z['H'], np.float64)
        assert np.allclose(np.asarray(_z['x0']), np.asarray(x0)), 'resume: init point differs from the saved mass file'
    else:
        H = np.stack([np.asarray(hvp1(xj, jnp.asarray(I[i])), np.float64) for i in range(x0.size)], 1); H = .5 * (H + H.T)
    ev, V = np.linalg.eigh(H)
    evc = metric_eigs(ev, a)
    Minv = (V / evc) @ V.T
    # 2026-11-10: both FINAL3 chains died twice with RESOURCE_EXHAUSTED ('Failed to allocate buffer for Literal') when the
    # sampling program compiled after warmup -- host RAM (70 GB nodes) holds every compiled program with the data baked in.
    # Drop the Hessian-vector program and any cached executables before building the sampler.
    import gc as _gc
    del hvp1; jax.clear_caches(); _gc.collect()
    meta = dict(n=int(x0.size), potential_at_init=float(pot(xj)), eig_min=float(ev[0]), eig_max=float(ev[-1]),
                n_clipped=int((ev < 1e-2).sum()), hessian_sec=round(_t.time() - t0))
    print(json.dumps(dict(stage='hmc_mass', **meta)), flush=True)
    (a.out / 'hmc_meta.json').write_text(json.dumps(dict(meta, args=vars(a) | {'init': str(a.init), 'out': str(a.out)},
                                                         config=os.environ.get('AGE_MODEL_CONFIG')), indent=1, default=str) + '\n')
    np.savez_compressed(a.out / 'hmc_init_mass.npz', H=H, Minv=Minv, x0=x0, names=np.asarray(list(coords.names) + ['log_sigma']))
    # --hmc_mass (2026-11-06): dense_adapt degrades the Hessian mass. numpyro's dense adaptation regularises the window covariance
    # with 1e-3 * 5/(n+5) I, which dwarfs this posterior's stiff variances (sd ~7e-4) and, from <=100 warmup draws, leaves
    # kappa ~1e5: on a Gaussian surrogate with this Sigma every draw hits depth 8 and min ESS is 6/300 vs 220/300 unadapted.
    # whitened_diag: sample u with x = x0 + L u, L = chol(Minv) (the Hessian geometry), and let warmup adapt a DIAGONAL mass in u
    # -- per-direction rescaling around the Hessian, needing only ~d variances, not d^2/2 covariances. Surrogate: min ESS 461/300.
    if a.hmc_mass == 'whitened_diag':
        Lw = jnp.asarray(np.linalg.cholesky(Minv)); xc = jnp.asarray(x0)
        pot_run = jax.jit(lambda u: potential(xc + Lw @ u)); init = jnp.zeros_like(xc)
        back = lambda U: np.asarray(xc)[None] + np.asarray(U) @ np.asarray(Lw).T
        if a.hmc_fixed_step:   # DIAGNOSTIC (2026-11-11): fixed leapfrog step, no step adaptation (mass still adapted in warmup)
            kernel = NUTS(potential_fn=pot_run, dense_mass=False, adapt_mass_matrix=True, max_tree_depth=a.hmc_depth, target_accept_prob=0.85,
                          step_size=float(a.hmc_fixed_step), adapt_step_size=False)
        else:
            kernel = NUTS(potential_fn=pot_run, dense_mass=False, adapt_mass_matrix=True, max_tree_depth=a.hmc_depth, target_accept_prob=0.85)
    else:
        init, back = jnp.asarray(x0), (lambda U: np.asarray(U))
        kernel = NUTS(potential_fn=pot, dense_mass=True, inverse_mass_matrix=jnp.asarray(Minv),
                      adapt_mass_matrix=(a.hmc_mass == 'dense_adapt'), max_tree_depth=a.hmc_depth, target_accept_prob=0.85)
    C = int(a.hmc_chains)
    # --hmc_progress (2026-11-08): numpyro's progress bar (~20 updates per warmup / segment: iteration, steps, step size,
    # acceptance) goes to the log, so the long warmup is no longer silent. Single chain -> 'sequential' (same sampler).
    mcmc = MCMC(kernel, num_warmup=a.hmc_warmup, num_samples=a.hmc_segment, num_chains=C,
                chain_method='sequential' if (C == 1 and a.hmc_progress) else 'vectorized', progress_bar=bool(a.hmc_progress))
    maxsteps = 2 ** int(a.hmc_depth) - 1

    def _diag(ex, Xall=None):   # extra diagnostics; never allowed to stop sampling
        out = {}
        try:
            pe = np.asarray(ex['potential_energy']); ns = np.asarray(ex['num_steps'])
            out.update(nonfinite_potential=int((~np.isfinite(pe)).sum()), frac_max_depth=round(float((ns >= maxsteps).mean()), 3),
                       accept_min=round(float(np.nanmin(np.asarray(ex['accept_prob']))), 3))
            if Xall is not None and Xall.shape[1] >= 8:
                from numpyro.diagnostics import effective_sample_size
                ess = np.asarray(effective_sample_size(Xall))      # Xall (chain, draw, dim)
                out.update(ess_min=round(float(np.nanmin(ess)), 1), ess_median=round(float(np.nanmedian(ess)), 1),
                           ess_log_sigma=round(float(ess[nc]), 1), n_nonfinite_draws=int((~np.isfinite(Xall)).any(-1).sum()))
        except Exception as e:      # noqa: BLE001
            out['diag_error'] = repr(e)[:200]
        return out
    Xhist = []
    key = jax.random.PRNGKey(a.seed)
    # 2026-11-10 (Audit 2 F10): dispersed starts for EVERY chain, chain 0 included and single-chain jobs too: z ~ N(0, sd^2) per
    # whitened direction = one draw from the Laplace approximation per chain (seeded by --seed; give each job its own seed).
    # --hmc_init_sd 0 starts every chain at the mode (the earlier single-chain behaviour).
    if a.hmc_init_sd > 0:
        _z = a.hmc_init_sd * np.random.default_rng(a.seed).standard_normal((C, x0.size))
        _zi = _z if C > 1 else _z[0]
        init = jnp.asarray(_zi) if a.hmc_mass == 'whitened_diag' else jnp.asarray(np.asarray(x0) + _zi @ np.linalg.cholesky(Minv).T)
        print(json.dumps(dict(stage='hmc_init', sd=a.hmc_init_sd, chains=C, z_rms=float(np.sqrt(np.mean(_z ** 2))),
                              potential_at_init=[float(pot_run(jnp.asarray(u))) if a.hmc_mass == 'whitened_diag' else float(pot(jnp.asarray(u)))
                                                 for u in (np.atleast_2d(np.asarray(init)))])), flush=True)
    elif C > 1:
        init = jnp.stack([init] * C)
    _ss = lambda: np.round(np.ravel(np.asarray(mcmc.last_state.adapt_state.step_size)), 5).tolist()
    # --hmc_resume (2026-11-10): both FINAL3 chains died with GPU RESOURCE_EXHAUSTED on the first sampling draw after a 2.8 h
    # warmup that was never saved. The HMC state (position, step size, adapted mass) is now pickled after warmup and after every
    # segment; --hmc_resume <state.pkl> skips warmup and continues sampling from it (same kernel / mass setting required).
    import pickle as _pk
    def _save_state(name):
        try:
            with open(a.out / name, 'wb') as fh:
                _pk.dump(jax.device_get(mcmc.last_state), fh)
        except Exception as e:      # noqa: BLE001
            print(json.dumps(dict(stage='hmc_state_save_error', err=repr(e)[:200])), flush=True)
    done, seg = 0, 0
    if a.hmc_resume:
        with open(a.hmc_resume, 'rb') as fh:
            _st = _pk.load(fh)
        if a.hmc_step_size:
            # --hmc_step_size (2026-11-10, user-approved): resume at a fixed smaller step (chain B3 diverged at .0169; A3 at .0120 did
            # not). The sampling kernel never adapts the step, so each segment stays a valid fixed-step NUTS kernel.
            _old = np.ravel(np.asarray(_st.adapt_state.step_size)).tolist()
            _st = _st._replace(adapt_state=_st.adapt_state._replace(
                step_size=jnp.full_like(jnp.asarray(_st.adapt_state.step_size), float(a.hmc_step_size))))
            print(json.dumps(dict(stage='hmc_step_size_override', old=_old, new=float(a.hmc_step_size))), flush=True)
        kernel.init(jax.random.PRNGKey(a.seed), 0, init_params=init, model_args=(), model_kwargs={})   # builds the sample fn
        mcmc._last_state = _st; mcmc.post_warmup_state = _st
        seg = 1   # skip warmup
        print(json.dumps(dict(stage='hmc_resume', state=str(a.hmc_resume), step_size=_ss())), flush=True)
    while done < a.hmc_samples and (_t.time() - t0) / 3600. < a.hmc_hours:
        ts = _t.time()
        if seg == 0:
            mcmc.warmup(key, init_params=init, extra_fields=('diverging', 'num_steps', 'potential_energy', 'accept_prob'),
                        collect_warmup=True)
            wx = {k: np.asarray(v).reshape(C, -1) for k, v in mcmc.get_extra_fields(group_by_chain=True).items()}
            wrow = dict(stage='hmc_warmup', sec=round(_t.time() - ts), mass=a.hmc_mass, chains=C,
                        mean_steps_by_quarter=[float(q.mean()) for q in np.array_split(wx['num_steps'], 4, axis=1)],
                        divergences=int(wx['diverging'].sum()), accept_last100=float(wx['accept_prob'][:, -100:].mean()),
                        step_size=_ss(), **_diag(wx))
            with open(a.out / 'hmc_trace.jsonl', 'a') as fh:
                fh.write(json.dumps(wrow) + '\n')
            print(json.dumps(wrow), flush=True)
            mcmc.post_warmup_state = mcmc.last_state
            _save_state('hmc_post_warmup_state.pkl')
            if a.hmc_stop_after_warmup:
                print(json.dumps(dict(stage='hmc_stop_after_warmup')), flush=True); return
            jax.clear_caches(); _gc.collect()   # free the warmup executable before the sample program compiles
            mcmc.run(mcmc.post_warmup_state.rng_key, extra_fields=('diverging', 'num_steps', 'potential_energy', 'accept_prob'))
        else:
            mcmc.post_warmup_state = mcmc.last_state
            mcmc.run(mcmc.post_warmup_state.rng_key, extra_fields=('diverging', 'num_steps', 'potential_energy', 'accept_prob'))
        Xc = back(np.asarray(mcmc.get_samples(group_by_chain=True)).reshape(C, a.hmc_segment, -1))   # (chain, draw, dim)
        ex = {k: np.asarray(v).reshape(C, -1) for k, v in mcmc.get_extra_fields(group_by_chain=True).items()}
        X = Xc.reshape(-1, Xc.shape[-1]); sig = np.exp(X[:, nc])
        cons = [{k: np.asarray(v) for k, v in coords.constrain(jnp.asarray(x[:nc])).items() if np.asarray(v).size <= 8} for x in X[::max(1, len(X) // 10)]]
        np.savez_compressed(a.out / f'hmc_seg{seg:03d}.npz', x=Xc, sigma=np.exp(Xc[..., nc]), n_coords=nc, **{f'extra_{k}': v for k, v in ex.items()},
                            step_size=np.asarray(mcmc.last_state.adapt_state.step_size))
        done += Xc.shape[1]
        Xhist.append(Xc)
        row = dict(segment=seg, draws_per_chain=done, chains=C, sec=round(_t.time() - ts), total_h=round((_t.time() - t0) / 3600., 2),
                   **_diag(ex, np.concatenate(Xhist, axis=1)),
                   divergences=int(ex['diverging'].sum()), mean_steps=float(ex['num_steps'].mean()), max_steps=int(ex['num_steps'].max()),
                   accept=float(ex['accept_prob'].mean()), step_size=_ss(),
                   sigma_mean=float(sig.mean()), potential_mean=float(ex['potential_energy'].mean()),
                   scalars_last={k: np.round(np.ravel(v), 4).tolist() for k, v in cons[-1].items() if k.startswith(('disease_rec', 'disease_delay', 'alpha_', 'concentration'))})
        with open(a.out / 'hmc_trace.jsonl', 'a') as fh:
            fh.write(json.dumps(row) + '\n')
        print(json.dumps(row), flush=True)
        _save_state('hmc_last_state.pkl')
        seg += 1
    print(json.dumps(dict(stage='hmc_done', draws=done, hours=round((_t.time() - t0) / 3600., 2))), flush=True)


def code_md5():
    """md5 of the files that define the objective (audit A5-10, 2026-11-10): this script, the model's forward / prior modules
    and the CBC observation module, as actually imported."""
    import hashlib, importlib
    out = {}
    for nm, path in (('laplace_fit.py', __file__),) + tuple((m.split('.')[-1] + '.py', getattr(importlib.import_module(m), '__file__', None))
                                                           for m in ('src.model.age_forward', 'src.model.age_priors', 'cbc_obs',
                                                                     'src.model.age_fields', 'src.model.data_loading')):
        try:
            out[nm] = hashlib.md5(open(path, 'rb').read()).hexdigest(); out[nm + '_path'] = str(path)
        except Exception as e:      # noqa: BLE001
            out[nm] = f'unavailable: {e!r}'[:120]
    return out


def metric_eigs(ev, a):
    """Eigenvalues used for the HMC / IS metric from the mode Hessian's eigenvalues ev.

    'clip' (the original): max(ev, 1e-2) -- a NEGATIVE eigenvalue (-393 at the 11-08 J200 final mode) becomes 1e-2, i.e. a
    proposal / mass sd of 10 along a direction whose curvature magnitude is ~400 (true local scale ~.05). 2026-11-09: the
    Laplace-IS run put every draw 1e4-1e6 nats above the mode and the fixed-Hessian HMC pilot collapsed to step 7e-5 on
    this metric. 'abs' (default from 11-09): max(|ev|, 1e-2) -- the softabs-style fix (Betancourt 2013): keep each
    direction's curvature MAGNITUDE as its scale."""
    mode = getattr(a, 'metric_eig', 'abs')
    return np.maximum(np.abs(ev), 1e-2) if mode == 'abs' else np.maximum(ev, 1e-2)


def run_is(a, parts, coords, x0, jax, jnp, t0):
    """Laplace approximation + Pareto-smoothed importance sampling (2026-11-08, user-approved plan).

    Target = the HMC target exactly (objective - log|Jacobian| - log sigma). Proposals around the mode x0 with covariance
    Minv (eigen-clipped inverse Hessian, as run_hmc): 'gauss' N(x0, Minv); 't5' multivariate Student-t, 5 df, same scale;
    'gauss15' N(x0, 1.5 Minv). log w = log p - log q. Pareto-k from a generalized-Pareto fit to the largest weights
    (M = min(.2 S, 3 sqrt(S)); scipy MLE, Vehtari et al. 2015/2024 PSIS diagnostic): k < .7 -> reweighted estimates are
    reliable. Writes is_summary.json (k, ESS, non-finite counts, top-weight coordinates) and is_draws.npz (all log w,
    the 50 highest-weight draws, and 200 importance-resampled draws per proposal)."""
    import time as _t
    from scipy.stats import genpareto
    nc = int(np.asarray(coords.x0).size)

    def potential(x):
        xs, lsg = x[:nc], x[nc]
        return parts(x)[0] - coords.log_jacobian(xs) - lsg
    pot = jax.jit(potential)
    gfun = jax.grad(potential)
    hvp1 = jax.jit(lambda x, v: jax.jvp(gfun, (x,), (v,))[1])
    xj = jnp.asarray(x0); I = np.eye(x0.size)
    H = np.stack([np.asarray(hvp1(xj, jnp.asarray(I[i])), np.float64) for i in range(x0.size)], 1); H = .5 * (H + H.T)
    ev, V = np.linalg.eigh(H); evc = metric_eigs(ev, a)
    L = V / np.sqrt(evc)                     # x = x0 + L z  -> cov L L^T = V diag(1/evc) V^T = Minv
    u0 = float(pot(xj)); d = x0.size
    names = list(coords.names) + ['log_sigma']; sizes = [int(np.asarray(coords.initial[k]).size) for k in coords.names] + [1]
    bounds = np.cumsum([0] + sizes)
    site_of = lambda j: names[int(np.searchsorted(bounds, j, side='right') - 1)] if j < bounds[-1] else 'extra'
    print(json.dumps(dict(stage='is_mass', n=d, potential_at_mode=u0, eig_min=float(ev[0]), eig_max=float(ev[-1]),
                          n_clipped=int((ev < 1e-2).sum()), hessian_sec=round(_t.time() - t0))), flush=True)
    rng = np.random.default_rng(a.seed); S = int(a.is_draws); summary = dict(n=d, potential_at_mode=u0, proposals={})
    out = {}
    for prop in [s.strip() for s in a.is_proposals.split(',') if s.strip()]:
        ts = _t.time(); g = rng.standard_normal((S, d))
        if prop == 't5':
            chi = rng.chisquare(5., S); z = g / np.sqrt(chi / 5.)[:, None]
            logq = -.5 * (5. + d) * np.log1p(np.sum(z ** 2, 1) / 5.)          # up to a constant (cancels in self-normalised IS)
        elif prop == 'gauss15':
            z = g * np.sqrt(1.5); logq = -.5 * np.sum(z ** 2, 1) / 1.5
        else:
            z = g; logq = -.5 * np.sum(z ** 2, 1)
        X = np.asarray(x0)[None] + z @ L.T
        U = np.empty(S)
        for i in range(S):
            try:
                U[i] = float(pot(jnp.asarray(X[i])))
            except Exception:       # noqa: BLE001
                U[i] = np.inf
            if (i + 1) % 250 == 0:
                print(json.dumps(dict(stage='is_progress', proposal=prop, done=i + 1, sec=round(_t.time() - ts),
                                      nonfinite=int((~np.isfinite(U[:i + 1])).sum()))), flush=True)
        logw = -(U - u0) - logq
        ok = np.isfinite(logw); lw = np.where(ok, logw, -np.inf); lw = lw - lw[ok].max()
        w = np.exp(lw); ess = float(w.sum() ** 2 / max((w ** 2).sum(), 1e-300))
        M = int(min(.2 * S, 3 * np.sqrt(S))); tail = np.sort(w[ok])[-M:]
        try:
            kh, _, _ = genpareto.fit(tail - tail.min(), floc=0.); kh = float(kh)
        except Exception:           # noqa: BLE001
            kh = float('nan')
        top = np.argsort(-lw)[:50]
        zt = np.abs(z[top]).mean(0); lead = np.argsort(-zt)[:8]
        res = dict(draws=S, nonfinite=int((~ok).sum()), pareto_k=round(kh, 3), ess=round(ess, 1), ess_frac=round(ess / S, 4),
                   max_weight_share=round(float(w.max() / w.sum()), 4), sec=round(_t.time() - ts),
                   delta_U_quantiles=np.round(np.nanpercentile(np.where(ok, U - u0, np.nan), [5, 50, 95]), 2).tolist(),
                   top_weight_whitened_dirs=[dict(eig=float(evc[j]), mean_abs_z=round(float(zt[j]), 2),
                                                  site=site_of(int(np.argmax(np.abs(V[:, j]))))) for j in lead])
        summary['proposals'][prop] = res; print(json.dumps(dict(stage='is_result', proposal=prop, **res)), flush=True)
        p = w / w.sum(); rs = rng.choice(S, size=200, replace=True, p=p) if np.isfinite(p).all() else np.arange(0)
        out[f'{prop}_logw'] = logw; out[f'{prop}_top_x'] = X[top]; out[f'{prop}_resampled_x'] = X[rs]
    (a.out / 'is_summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    np.savez_compressed(a.out / 'is_draws.npz', x0=np.asarray(x0), eig=ev, names=np.asarray(names), bounds=bounds, **out)
    print(json.dumps(dict(stage='is_done', hours=round((_t.time() - t0) / 3600., 2))), flush=True)


def run_curv(a, parts, coords, x0, jax, jnp, t0):
    """Curvature profile along the extreme Hessian directions (2026-11-09; HMC-geometry diagnostic).

    Same target as run_is / run_hmc. At the mode x0: Hessian H = V diag(ev) V^T. For each of the --curv_profile stiffest
    eigenvectors and every direction with ev < 1e-2 (clipped in the HMC / IS metric), walk x(t) = x0 + t v / sqrt(max(|ev|,
    1e-2)) for t in whitened-sd units and record U(x(t)) - U(x0), the directional slope g.v and the directional curvature
    c(t) = v^T H(x(t)) v. A Gaussian has U = t^2/2 and c(t)/c(0) = 1 everywhere; a ratio that moves by orders of magnitude
    within +-3 sd means no fixed metric fits that direction (step size set by the worst point). Writes curv_profile.json."""
    import time as _t
    nc = int(np.asarray(coords.x0).size)

    def potential(x):
        xs, lsg = x[:nc], x[nc]
        return parts(x)[0] - coords.log_jacobian(xs) - lsg
    pot = jax.jit(potential)
    gfun = jax.grad(potential)
    gj = jax.jit(gfun)
    hvp1 = jax.jit(lambda x, v: jax.jvp(gfun, (x,), (v,))[1])
    xj = jnp.asarray(x0); I = np.eye(x0.size)
    if a.curv_dirs_from:   # reuse saved directions: V holds only the saved columns; map them back to full-index positions
        _z = np.load(a.curv_dirs_from); ev = np.asarray(_z['eig']); _idx = np.asarray(_z['idx'])[:int(a.curv_profile)]
        V = np.zeros((x0.size, x0.size)); V[:, _idx] = np.asarray(_z['V'])[:, :_idx.size]
    else:
        H = np.stack([np.asarray(hvp1(xj, jnp.asarray(I[i])), np.float64) for i in range(x0.size)], 1); H = .5 * (H + H.T)
        ev, V = np.linalg.eigh(H)
    u0 = float(pot(xj))
    names = list(coords.names) + ['log_sigma']; sizes = [int(np.asarray(coords.initial[k]).size) for k in coords.names] + [1]
    bounds = np.cumsum([0] + sizes)
    site_of = lambda j: names[int(np.searchsorted(bounds, j, side='right') - 1)] if j < bounds[-1] else 'extra'

    def loading(v):
        tot = {}
        for j in range(v.size):
            s = site_of(j); tot[s] = tot.get(s, 0.) + float(v[j] ** 2)
        return {k: round(w, 3) for k, w in sorted(tot.items(), key=lambda kv: -kv[1])[:4]}
    print(json.dumps(dict(stage='curv_mass', n=x0.size, potential_at_mode=u0, eig_min=float(ev[0]), eig_max=float(ev[-1]),
                          n_neg=int((ev < 1e-2).sum()), hessian_sec=round(_t.time() - t0))), flush=True)
    idx = list(range(x0.size - 1, x0.size - 1 - int(a.curv_profile), -1)) + [int(i) for i in np.where(ev < 1e-2)[0]]
    if a.curv_dirs_from:
        idx = [int(i) for i in _idx]
    ts = [float(t) for t in a.curv_steps.split(',')]
    out = dict(potential_at_mode=u0, eig=ev.tolist(), directions=[])
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out / 'curv_dirs.npz', x0=np.asarray(x0), eig=ev, V=V[:, idx], idx=np.asarray(idx))
    if a.curv_terms:   # per-likelihood-term changes along each direction: which term carries a kink / wall
        pterms = jax.jit(lambda x: parts(x)[1])
        base = {k: float(v) for k, v in pterms(xj).items() if np.ndim(v) == 0}
        def term_deltas(x):
            d = {k: float(v) - base[k] for k, v in pterms(x).items() if k in base}
            return {k: round(v, 4) for k, v in d.items() if abs(v) > 1e-3}
    for i in idx:
        v = V[:, i]; sc = 1. / np.sqrt(max(abs(ev[i]), 1e-2)); rows = []
        for t in ts:
            x = jnp.asarray(np.asarray(x0) + t * sc * v)
            try:
                du = float(pot(x)) - u0; sl = float(np.dot(np.asarray(gj(x)), v)) * sc
                c = float(np.dot(np.asarray(hvp1(x, jnp.asarray(v))), v))
            except Exception:       # noqa: BLE001
                du = sl = c = float('nan')
            rows.append(dict(t=t, dU=round(du, 4), slope_white=round(sl, 4), curv=c, curv_ratio=round(c / ev[i], 4) if ev[i] else None))
            if a.curv_terms:
                try:
                    rows[-1]['terms'] = term_deltas(x)
                except Exception:   # noqa: BLE001
                    rows[-1]['terms'] = None
        d = dict(index=i, eig=float(ev[i]), loading=loading(v), profile=rows)
        out['directions'].append(d); print(json.dumps(dict(stage='curv_dir', **d)), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'curv_profile.json').write_text(json.dumps(out, indent=1) + '\n')
    if a.curv_dump:   # "POS:t1,t2,..." -> POS-th profiled direction; eager parts() at each t; save the CBC arrays
        pos, tl = a.curv_dump.split(':'); i = idx[int(pos)]; v = V[:, i]; sc = 1. / np.sqrt(max(abs(ev[i]), 1e-2))
        for t in [float(s) for s in tl.split(',')]:
            a._dump.clear(); _res = parts(jnp.asarray(np.asarray(x0) + t * sc * v))
            np.savez_compressed(a.out / f'dump_dir{i}_t{t:+.3f}.npz', **{k: np.asarray(w) for k, w in a._dump.items()})
            print(json.dumps(dict(stage='curv_dump', direction=i, t=t, objective=float(_res[0]),
                                  cbc_count_nll=float(_res[1]['cbc_count_nll']), marginal_obs=float(_res[1]['marginal_obs']),
                                  keys=sorted(a._dump))), flush=True)
    print(json.dumps(dict(stage='curv_done', hours=round((_t.time() - t0) / 3600., 2))), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--maxiter', type=int, default=3000)
    p.add_argument('--fd_check', type=int, default=0, help='code_mv: N random-direction checks of the gradient vs central finite differences at x0, then exit')
    p.add_argument('--fd_h', type=float, default=1e-4)
    p.add_argument('--fd_names', default='', help='code_mv: comma list of model sites whose (first) coordinate is also FD-checked')
    p.add_argument('--drop_pseudozeros', action='store_true', help='FINAL MODEL (DECISIONS P1): give the lineage 1902-39 '
                   'pseudo-zero BBS rows (no route id) zero training weight; their cell-years must then be in --range_absence '
                   '(range_absence_final.npz carries them, except cell-years the specimen term scores) -- asserted at load. '
                   'Without this flag they are counted ON TOP of --range_absence.')
    p.add_argument('--perturb', type=float, default=0.0, help='DIAGNOSTIC: add N(0, sd) to the MODEL coordinates of x0 (unconstrained '
                   'scale; seed --seed) before fitting -- probes whether the optimum is unique (basin check)')
    p.add_argument('--laplace_warm', action='store_true', help='warm-start the inner route-effect Newton from the route effects at '
                   'the last accepted iterate (default: from 0). With conc_density_power a route conditional can be bimodal; a cold '
                   'start can switch modes under a tiny parameter change (a ~.16-nat jump that stalls L-BFGS, J110 2026-11-07). The '
                   'objective is fixed within an iteration (line search) and moves with the accepted point between iterations.')
    p.add_argument('--nu_resume', type=int, default=1, help='reload fix 2026-11-16: 1 = keep the saved native_departure_r of --init '
                   '(free nu) instead of resetting it to the overlay native_departure.init. 0 (old default) resets nu at every '
                   'start, so a reload / segment restart / HMC start is NOT at the saved mode (~+100 nat at 02_MV fits)')
    p.add_argument('--maxcor', type=int, default=200)
    p.add_argument('--sigma0', type=float, default=None, help='start sigma (default: init laplace_route_sigma or overlay sigma_u)')
    p.add_argument('--newton', type=int, default=30)
    p.add_argument('--fix', default='')
    p.add_argument('--fix_sigma', action='store_true', help='hold sigma at sigma0 (Laplace marginal at a pinned scale)')
    p.add_argument('--seed', type=int, default=20261105)
    p.add_argument('--agh', type=int, default=0, help='Laplace accuracy check at --init: per-route adaptive Gauss-Hermite with K and 2K nodes; no fit')
    p.add_argument('--hessian_only', action='store_true', help='write the full Hessian eigen-spectrum at --init (no fit): hessian.json + hessian.npz')
    p.add_argument('--hmc', action='store_true', help='NUTS from --init (a converged Laplace MAP) instead of a fit')
    p.add_argument('--grad_sites', action='store_true', help='kink diagnostic: per-site gradient at --init with finite-difference checks')
    p.add_argument('--hmc_warmup', type=int, default=300)
    p.add_argument('--hmc_samples', type=int, default=1000)
    p.add_argument('--hmc_segment', type=int, default=50, help='samples per saved segment')
    p.add_argument('--hmc_stop_after_warmup', type=int, default=0, help='1: save the post-warmup state and exit (resume in a fresh process)')
    p.add_argument('--hmc_fixed_step', type=float, default=0.0, help='DIAGNOSTIC (2026-11-11): whitened_diag NUTS with this FIXED step, adapt_step_size False (mass still adapted in warmup); 0 = off')
    p.add_argument('--hmc_step_size', type=float, default=0.0, help='with --hmc_resume: override the saved step size (0 = keep)')
    p.add_argument('--hmc_resume', type=str, default=None, help='pickled HMC state (hmc_post_warmup_state.pkl / hmc_last_state.pkl): skip warmup, continue sampling')
    p.add_argument('--hmc_depth', type=int, default=8)
    p.add_argument('--hmc_chains', type=int, default=1, help='NUTS chains, vectorized on one device (dispersed starts)')
    p.add_argument('--hmc_init_sd', type=float, default=1.0, help='HMC start of every chain: x0 + sd x one standard-normal draw in '
                   'the whitened (Hessian) coordinates, i.e. a Laplace-approximation draw at sd 1; 0 = start at the mode')
    p.add_argument('--hmc_mass', default='dense_adapt', choices=['dense_adapt', 'hessian_fixed', 'whitened_diag'],
                   help='dense_adapt = numpyro dense adaptation from the Hessian start (old default; degrades: see run_hmc); '
                   'hessian_fixed = keep the inverse-Hessian mass; whitened_diag = Hessian-whitened coords + diagonal adaptation (recommended)')
    p.add_argument('--hmc_hours', type=float, default=46., help='stop starting new segments after this many hours')
    p.add_argument('--hmc_progress', type=int, default=1, help='1 = numpyro progress bar in the log (warmup visibility); 0 = off')
    p.add_argument('--is_draws', type=int, default=0, help='>0: Laplace + importance sampling from --init (run_is) instead of a fit')
    p.add_argument('--is_proposals', default='gauss,t5,gauss15', help='comma list of IS proposals: gauss, t5, gauss15')
    p.add_argument('--metric_eig', default='abs', choices=['abs', 'clip'], help='HMC / IS metric from the mode Hessian: abs = '
                   'max(|eig|, 1e-2) (default since 2026-11-09), clip = max(eig, 1e-2) (original; negative directions get sd 10)')
    p.add_argument('--curv_profile', type=int, default=0, help='>0: curvature profile (run_curv) along this many stiffest '
                   'Hessian directions plus every non-positive one, from --init, instead of a fit')
    p.add_argument('--cbc_inner_iters', type=int, default=40, help='clipped-Newton iterations of the CBC count circle-effect '
                   'inner Laplace solve (default 40 = the original)')
    p.add_argument('--curv_dirs_from', default=None, help='--curv_profile: reuse eig / directions from a previous curv_dirs.npz '
                   '(skips the Hessian); --curv_profile then means "profile the first N saved directions"')
    p.add_argument('--curv_dump', default=None, help='--curv_profile: "POS:t1,t2" -- for the POS-th profiled direction, '
                   'evaluate parts eagerly at each t and save the CBC count arrays (A, per-row ll, circle effects, N_land)')
    p.add_argument('--curv_terms', action='store_true', help='--curv_profile: also record each likelihood term\'s change')
    p.add_argument('--curv_steps', default='-4,-3,-2,-1,-.5,-.25,0,.25,.5,1,2,3,4', help='whitened-sd offsets for --curv_profile')
    p.add_argument('--cbc_counts', default=None, help='cbc_early.npz: CBC COUNT likelihood 1902-65 (user 2026-11-07); see --cbc_count_mode')
    p.add_argument('--cbc_include_holdout', action='store_true', help='--cbc_counts: also score the rows flagged cbc_train = 0 '
                   '(the early-CBC spatial holdout, 4,229 of 14,740 rows <= 1965). User 2026-11-09: final all-data fits include them (D2).')
    p.add_argument('--cbc_count_mode', default='era', choices=['era', 'latent'],
                   help='era: presence-only before 1940 and for 1940s rows without effort; counts (incl. zeros) where effort is '
                   'recorded from 1940; 1950-65 rows without effort IMPUTED (circle median of recorded log effort, else the year '
                   'trend). latent: counts and zeros for all 1902-65 rows; missing log effort ~ N(m(t), tau^2), m / tau fitted '
                   'on the RECORDED efforts only (fixed, so counts cannot move them), integrated by moment-matching into the NB')
    p.add_argument('--cbc_winter_drift', action='store_true', help='CBC scale rises with years since the CIRCLE first recorded the '
                   'species (data-based): s + gamma (1 - exp(-dt / 10)), gamma ~ N(0, 1) -- winter concentration in newly colonised areas '
                   '(Weiss 1997: CBC grew 2.5-5x faster than breeding counts), an observation effect, not growth')
    p.add_argument('--cbc_presence', default=None, help='cbc_early.npz: add a PRESENCE-ONLY term for positive early-CBC circle-years (1902-65)')
    p.add_argument('--presence_k', type=float, default=0.43724203275856455)
    p.add_argument('--establishment_dates', default=None, help='npz from establishment_build.py: two-sided establishment '
                   'windows per state [first occurrence, first breeding] on a smooth mated-fraction indicator')
    p.add_argument('--estab_theta', type=float, default=0.5)
    p.add_argument('--estab_tau', type=float, default=0.05)
    p.add_argument('--cbc_rate', default=None, help='npz from cbc_rate_build.py: invasion-era CBC counts with effort; NB2 with free '
                   'source scale s, effort power p, log phi (3 trailing coordinates) and circle effects N(0,1) integrated by Laplace')
    p.add_argument('--disease_depression', type=float, default=None, help='SD (log scale) of a likelihood on the model '
                   'disease-on / disease-off abundance ratio by years since documented local arrival (1-5 yr), East cells dense before '
                   'the epizootic, matched to Hochachka & Dhondt 2000 Fig. 2 medians (% of a saturating Gompertz expectation)')
    p.add_argument('--depression_drift', type=float, default=None, help='SD (log scale) of N(0, SD) on log(ratio 2010-25 / ratio at 5 yr): '
                   'the depression does not keep deepening (literature: stable after ~3 yr; Hochachka et al. 2021)')
    p.add_argument('--synthetic_y', default=None, help='known-truth bias test: replace the BBS counts with synth_bbs.py output (same rows)')
    p.add_argument('--bbs_year_balance', type=float, default=0.0, help='p: route rows of year t weighted min(1, (n_ref / n_t)^p), '
                   'n_ref = mean training route rows per year 1966-75; p 1 equalises the total weight of every year (user 2026-11-06)')
    p.add_argument('--bbs_weight', type=float, default=1.0, help='weight on the BBS marginal likelihood (route-marginal NLL); '
                   'set from the within-route residual autocorrelation (AR1 ESS factor ~.88, resid_autocorr.py), not a free nudge')
    p.add_argument('--nest_weight', type=float, default=1.0, help='DIAGNOSTIC: total weight on the NestWatch log-likelihood (the model '
                   'already includes it once; adds (w - 1) x its value). User: re-weighting is a last nudge')
    p.add_argument('--bbl', default=None, help='R83 port: BBL adult dead-recovery m-array (bbl_prep.py); Seber likelihood on the '
                   'model adult survival at the banding cells + 12 reporting-rate logits (3 regions x 4 eras; 12 trailing coordinates)')
    p.add_argument('--bbl_until', type=int, default=1993, help='censor BBL intervals after this year (pre-disease)')
    p.add_argument('--year_wiggle', type=float, default=0., help='HalfNormal scale of a region (W/Plains/E) x year (1966-2025) '
                   'observation effect on BBS means, HIGH-PASSED (anything smooth at --year_wiggle_knot removed), so it absorbs short '
                   'transients / decadal wiggles but cannot carry a trend. 0 = off.')
    p.add_argument('--year_wiggle_knot', type=float, default=8.)
    p.add_argument('--bbl_disease', action='store_true', help='apply the model epizootic added mortality (disease target = survival) to '
                   'the BBL survival path: S = Sa (1 - amp * hill(N)), N = census density of the year (the forward uses the post-dispersal '
                   'pre-survival density; close). Needed when --bbl_until extends past the 1994 arrival.')
    p.add_argument('--bbl_weight', type=float, default=1.0, help='DIAGNOSTIC weight on the BBL log-likelihood (user: re-weighting is a last nudge)')
    p.add_argument('--sa_anchor', default=None, help='R81b port: "mean,sd" Normal anchor on mean adult survival over occupied EAST cells 1966-93')
    p.add_argument('--late_prior_cell', type=float, default=None, help='R103b port (DIAGNOSTIC comparator only, user ruling): '
                   'independent N(0, SD) on every occupied cell 1993 -> 2010 change of logit Sa, logit Sj, log Fmax')
    p.add_argument('--cbc_weight', type=float, default=1.0, help='DIAGNOSTIC tempering of the CBC rate NLL (user: re-weighting is a last nudge)')
    p.add_argument('--oor', default=None, help='11-24 synthetic out-of-range cell-years (oor_build.py); Allee-gated loss')
    p.add_argument('--oor_weight', type=float, default=1.0); p.add_argument('--oor_power', type=float, default=4.0)
    p.add_argument('--range_absence', default=None, help='npz (t, row, col, w) absence constraints; final model: '
                   'range_absence_final.npz (range_absence_final.py: pre-1940 footprint incl. pseudo-zero cell-years, 1940-65 '
                   'outside the envelopes, 400 km halo; minus CBC-positive / release-area / specimen-scored cell-years)')
    p.add_argument('--cbc_source', default='union', choices=['union', 'bbl'], help='CBC circle source model: union (as before) '
                   'or bbl = BBL-anchored winter movement of breeders (cbc_obs.py); needs --cbc_bbl_pairs')
    p.add_argument('--cbc_bbl_pairs', default=None, help='bbl_summer_winter_pairs.csv (p14_bbl_sw.py)')
    p.add_argument('--cbc_drift', default='none', choices=['none', 'lin'], help='global CBC detection drift per decade (gam ~ N(0,1)); '
                   'alternative to --cbc_winter_drift (same slot)')
    p.add_argument('--route_skew', action='store_true', help='route effects ~ CENTRED skew-normal (mean 0, var 1, shape alpha ~ '
                   'N(0,5^2), one global parameter) instead of N(0,1): the fitted route effects are right-skewed (2026-11-09)')
    p.add_argument('--native_viable', default=None, help='FINAL MODEL (2026-11-08; regions by CEC L-I ecoregion since 11-10, '
                   'native_viable_cells_eco.npz): npz of land-cell indices of NATIVE specimen '
                   'cells by region (keys mex, us): one-sided penalty when the regional mean log potential lambda in the first model '
                   'year falls below 0 -- the native range must be viable under 1902 habitat, as the seed (at capacity) assumes')
    p.add_argument('--native_viable_scale', type=float, default=.05, help='SD on the regional mean log lambda below 0')
    p.add_argument('--specimen_counts', action='store_true', help='specimens as COUNTS per cell-decade, NB2 with a fitted size '
                   '(specimen_lik.specimen_nll_counts) instead of presence / absence; adds one nuisance (log phi ~ N(0, 2))')
    p.add_argument('--specimens', default=None, help='effort-aware museum-specimen occupancy likelihood 1880-1940 (specimen_lik.py, '
                   'lever subagent round 5): precomputed cache npz from specimen_cache_build.py (replaces RP2 / presence-only specimens)')
    p.add_argument('--natal', default=None, help='BBL banding-movement likelihood (natal juveniles + adult breeding '
                   'dispersal; natal_lik.py): path to natal_records.npz (juv, adult arrays from natal_lik.map_records)')
    p.add_argument('--natal_form', default='class', choices=['class', 'cell'])
    p.add_argument('--natal_t_offset', type=int, default=1)
    p.add_argument('--natal_weight', type=float, default=1.0, help='DIAGNOSTIC only; leave 1')
    p.add_argument('--natal_gamma_fixed', type=float, default=None, help='DIAGNOSTIC (2026-11-11): hold the natal adult-tail/reporting composite gamma at this value (e.g. 0); default None = estimated')
    p.add_argument('--trough', default=None, help='DIAGNOSTIC "W,M": add 0.5 W max(D + M, 0)^2, D = 1902-1950 mean of '
                   '(mean potential lambda over Great Plains cells - over Eastern Temperate Forests cells); needs --trough_cells')
    p.add_argument('--trough_cells', default=None, help='npz with land-cell indices gp, etf (CEC Level I 9 / 8)')
    # ---- laplace_fit_diag.py (code_diag, 2026-11-11): DIAGNOSTIC flags, all default off ----
    p.add_argument('--trough_pin', default=None, help='DIAGNOSTIC (F3) "W,D0": add 0.5 W (D - D0)^2, D the --trough statistic '
                   '(1902-1950 mean of GP-mean minus ETF-mean potential lambda); two-sided; needs --trough_cells')
    p.add_argument('--zdev_scale', type=float, default=None, help='DIAGNOSTIC (F5) c: Z(x,t) -> Zref(x) + c (Z(x,t) - Zref(x)), '
                   'Zref = the readout.split ref-window per-cell mean (data Z_ref); applied identically to Z_disp (Z_disp_ref) and to '
                   'segmented path features if loaded (path average is linear in Z). Requires readout.split.')
    p.add_argument('--cbc_holdout_score', action='store_true', help='DIAGNOSTIC SCORER (F5): the CBC count term scores the training '
                   'AND the held-out rows (cbc_train = 0) up to 1965, with the effort trend fitted on the TRAINING rows only, exactly as in '
                   'a holdout-withheld fit. Use with --maxiter 0 at the fitted best_params and the fit data flags (no '
                   '--cbc_include_holdout): held-out NLL = this cbc_count_nll - the fit cbc_count_nll = -log p(y_heldout | y_train) '
                   '(Laplace over the circle effects; 580 of the 1,150 held-out circles also have training rows).')
    p.add_argument('--arrays_as_args', action='store_true', help='DIAGNOSTIC (memory): pass ALL model data arrays to the jitted '
                   'objective as ARGUMENTS (fails on learned-kernel fits: lk_Zd_logb is read concretely). Superseded by the default '
                   'large-arrays-as-arguments path (--arg_min_mb); kept for old task files.')
    p.add_argument('--arg_min_mb', type=float, default=16.0, help='code_mv 2026-11-13 (litfix): data arrays of at least this size '
                   'enter the jitted objective as ARGUMENTS; smaller ones stay closed over (compile-time constants, as before). The '
                   'closure embedded every array as an HLO constant (5.47 GB on learned-kernel fits with the three Z_disp nodes), and '
                   'the value-and-grad compile then died on the A100 nodes with RESOURCE_EXHAUSTED "Failed to allocate buffer for '
                   'Literal". Same arithmetic (objective checked to < 1e-6 rel). Negative = the old full closure.')
    p.add_argument('--compounding_lambda0', type=float, default=.01, help='DIAGNOSTIC: start value of path_compounding_lambda '
                   'when the init has none (path_compounding enabled in the overlay)')
    p.add_argument('--range_presence', default=None, help='npz from range_presence_build.py: (t, land cell) native-range PRESENCE '
                   'constraints, cost w * -log(1 - (1 + N/k)^-k) (the censored NB2 event paired with the absences)')
    p.add_argument('--range_presence_persist', type=float, default=None, help='persistence pi = P(cell occupied in the '
                   'presence year | occupied 1966-69): cost -log[pi P(det|N) + 1 - pi] (lever subagent round 4; DIAGNOSTIC, '
                   'pi should come from historical resurvey persistence, not tuning)')
    p.add_argument('--range_presence_k', type=float, default=None, help='k for --range_presence only (default: --presence_k); '
                   'large k -> Poisson detection 1 - e^-N, i.e. an occupancy-like constraint that stops rewarding density sooner')
    p.add_argument('--route_mean', action='store_true', help='free route-effect mean m ~ N(0,1): u = m + sigma e (an observation intercept on route rows)')
    p.add_argument('--precond_stiff', action='store_true', help='PRECONDITIONED RESTARTS (2026-11-10 v2-stall diagnosis, SANDBOX 01:40): '
                   'the objective can have ONE direction with curvature ~1e15 (manifold_factor + alpha_a/j/k) next to a real cliff; '
                   'plain L-BFGS then stops on relative reduction with a huge gradient. Each cycle optimises y with x = xc + P y, '
                   'P = I + (1/kappa - 1) v v^T, v = gradient direction at the cycle start xc, kappa = sqrt(v^T H v) (one HVP); '
                   'v and kappa are re-estimated every --precond_every iterations. OFF by default (plain L-BFGS unchanged).')
    p.add_argument('--precond_full', action='store_true', help='as --precond_stiff but whiten with the full Hessian at each cycle start '
                   '(n HVPs; P = V |Lambda|_floor^-1/2 V^T, eigenvalue floor --precond_floor)')
    p.add_argument('--precond_every', type=int, default=50, help='L-BFGS iterations per preconditioned cycle')
    p.add_argument('--precond_cycles', type=int, default=20, help='maximum preconditioned cycles (total iterations still capped by --maxiter)')
    p.add_argument('--precond_floor', type=float, default=1.0, help='--precond_full: |eigenvalue| floor before the inverse square root')
    p.add_argument('--newton_tr', action='store_true', help='TRUST-REGION NEWTON with the EXACT Hessian (2026-11-10, user): the dense '
                   'Hessian of the same objective L-BFGS uses (all blocks; forward-over-reverse HVP columns, symmetrised), an exact '
                   'eigen-decomposition trust-region step (handles indefinite H, hard case), stop on the Newton decrement '
                   '(1/2 g^T H^-1 g < --newton_tol, H positive definite) or |g| < --newton_gtol -- NOT the relative-reduction rule. '
                   'Logs objective, grad_l2, decrement, radius, eigen range per iteration; checkpoints best_params every iteration. '
                   '--maxiter = Newton iterations. OFF by default.')
    p.add_argument('--newton_tol', type=float, default=1e-3, help='--newton_tr: stop when the Newton decrement < this (nats)')
    p.add_argument('--newton_gtol', type=float, default=1e-3, help='--newton_tr: stop when |g| < this')
    p.add_argument('--newton_radius', type=float, default=.1, help='--newton_tr: initial trust radius (unconstrained coordinates)')
    p.add_argument('--newton_radius_max', type=float, default=10., help='--newton_tr: largest trust radius')
    p.add_argument('--newton_hbatch', type=int, default=1, help='--newton_tr: Hessian columns per vmapped HVP batch (1 = one at a time)')
    p.add_argument('--newton_inner', type=int, default=30, help='--newton_tr: trust-region shrinks per iteration before giving up')
    p.add_argument('--precond_tol', type=float, default=1e-3, help='stop the cycles when one cycle improves the objective by less than this (nats)')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    root = Path(os.environ['TAKEOVER_CODE_ROOT'])
    sys.path.insert(0, str(root / 'research' / 'exp'))
    import jax, jax.numpy as jnp
    from jax.scipy.special import gammaln
    from numpyro import handlers
    from numpyro.infer.util import log_density
    from scipy.optimize import minimize
    from harness import Sandbox, ap
    from src.model import hmc_common as hc
    from src.config_utils import load_age_model_config
    from local_map_coordinates import MapCoordinates

    t0 = time.time()
    ofx = load_age_model_config()['population_model']['observation']['observer_effect']
    sig_cfg, sig_scale = float(ofx['sigma_u']), float(ofx.get('sigma_prior_scale', 1.0))
    sb = Sandbox(os.environ['SBX_REFINED'])
    if a.zdev_scale is not None:   # F5 swing amplitude (code_diag): shrink every cell's deviation from its ref-window mean
        _c = float(a.zdev_scale); sb.data = dict(sb.data)
        for _k, _rk in (('Z_gathered', 'Z_ref'), ('Z_disp_gathered', 'Z_disp_ref'), ('Z_disp_seg_gathered', 'Z_disp_seg_ref')):
            if _k not in sb.data:
                continue
            if _rk not in sb.data:
                raise ValueError(f'--zdev_scale needs {_rk} (readout.split)')
            _X = np.asarray(sb.data[_k]); _R = np.asarray(sb.data[_rk], np.float64); _dt = _X.dtype
            _Y = np.empty(_X.shape, _dt)
            for _t in range(_X.shape[0]):
                _Y[_t] = (_R + _c * (_X[_t].astype(np.float64) - _R)).astype(_dt)
            _dev0 = float(np.abs(_X - _R.astype(_dt)).mean()); _dev1 = float(np.abs(_Y - _R.astype(_dt)).mean())
            sb.data[_k] = jnp.asarray(_Y) if not isinstance(sb.data[_k], np.ndarray) else _Y
            del _X, _Y
            print(json.dumps(dict(stage='zdev_scale', key=_k, c=_c, mean_abs_dev_before=_dev0, after=_dev1)), flush=True)
    if a.synthetic_y:   # known-truth bias test: synthetic counts replace the real BBS rows everywhere (model obs term + Laplace)
        _ys = np.load(a.synthetic_y)['y']
        _yo = np.asarray(sb.data['observed_results'])
        if _ys.shape != _yo.shape:
            raise ValueError(f'synthetic_y shape {_ys.shape} != observed_results {_yo.shape}')
        sb.data = dict(sb.data); sb.data['observed_results'] = jnp.asarray(np.where(np.isfinite(_yo), _ys, _yo), dtype=jnp.asarray(_yo).dtype)
        print(json.dumps(dict(stage='synthetic_y', file=a.synthetic_y)), flush=True)
    lat = {k: jnp.asarray(v) for k, v in sb.lat.items()}
    with np.load(a.init) as saved:
        lat.update({k: jnp.asarray(saved[k]) for k in saved.files if not k.startswith('laplace_route_')})
        s_init = float(saved['laplace_route_sigma']) if 'laplace_route_sigma' in saved.files else sig_cfg
        _init_has_lineage = 'lineage_delta' in saved.files
        lat_init_keys = set(saved.files)
        _eps_saved = np.asarray(saved['observer_route_eps'], np.float64) if 'observer_route_eps' in saved.files else None
        _m_saved = float(saved['laplace_route_mean']) if 'laplace_route_mean' in saved.files else 0.0
    sigma0 = a.sigma0 if a.sigma0 is not None else s_init
    if getattr(ap, 'LINEAGE', False) and not _init_has_lineage:   # (Sandbox.lat carries a RANDOM draw of it)   # start a new lineage offset at its prior centre
        lat['lineage_delta'] = jnp.asarray(float(ap._LIN.get('loc', 0.0)))   # (not a random prior draw: e^delta explodes)
        print(json.dumps(dict(stage='lineage_init', delta=float(lat['lineage_delta']))), flush=True)
    if dict(ap._MANIFOLD_PRIOR.get("fec_free") or {}).get("enabled") and 'fec_free_dev' not in lat_init_keys:   # code_fdec1121
        lat['fec_free_dev'] = jnp.zeros_like(jnp.asarray(lat['manifold_factor']))
    if getattr(ap, 'ADULT_RES', False) and 'adult_res_rho' not in lat_init_keys and os.environ.get('HOUFIN_ADULT_RES_RHOPIN', '') == '':
        lat['adult_res_rho'] = jnp.asarray(float(os.environ.get('HOUFIN_ADULT_RES_RHOINIT', '0.7')))   # prior mean, not a draw
        print(json.dumps(dict(stage='adult_res_init', rho=float(lat['adult_res_rho']))), flush=True)
    if getattr(ap, 'PATH_COMPOUNDING', False) and 'path_compounding_lambda' not in lat_init_keys:
        lat['path_compounding_lambda'] = jnp.asarray(float(a.compounding_lambda0))   # not a random HalfNormal draw
        print(json.dumps(dict(stage='compounding_init', lam=float(a.compounding_lambda0), n_seg=int(ap._COMP.get('n_seg', 4)),
                              reference=str(ap._COMP.get('reference', 'endpoint')), terms=str(ap._COMP.get('terms', 'coupled')),
                              lambda_scale=float(ap._COMP.get('lambda_scale', .25)))), flush=True)
    if getattr(ap, 'ENCOUNTER_TYPE', False) and 'natal_live_home_delta' not in lat_init_keys:   # code_mv: start near no home
        lat['natal_live_home_delta'] = jnp.asarray(.01)    # excess (delta > 0 on the log scale; not a random half-normal draw)
        print(json.dumps(dict(stage='encounter_type_init', delta=.01, delta_sd=float(ap._ENC.get('delta_sd', 2.0)))), flush=True)
    if getattr(ap, 'CALENDAR', False) and 'calendar_increments' not in lat_init_keys:   # code_diag F10: start at g = 0
        lat['calendar_increments'] = jnp.zeros(len(ap.CAL_KNOTS) - 1)
        print(json.dumps(dict(stage='calendar_init', knots=ap.CAL_KNOTS, rw_sd=float(ap._CAL.get('rw_sd', .5)), g=0.)), flush=True)
    if dict(getattr(ap, '_LK', {}) or {}).get('enabled'):   # nucal learned_kernel: log-multipliers start at 0 (= the base kernels)
        for _k in ('lk_log_scale', 'lk_log_scale_W', 'lk_log_scale_E', 'lk_log_scale_juvW', 'lk_log_scale_juvE', 'lk_log_scale_adW',
                   'lk_log_scale_adE', 'lk_log_shape_juv', 'lk_log_shape_ad', 'lk_log_scale_juv', 'lk_log_scale_ad'):
            if _k not in lat_init_keys:
                lat[_k] = jnp.asarray(0.0)
    if getattr(ap, 'NATK', False):   # patch_natk: native deviations start at 0 (native kernels = introduced), not a prior draw
        for _k in ('natk_dlog_common', 'natk_dlog_juv', 'natk_dlog_ad') + (('natk_shape_z_juv', 'natk_shape_z_ad') if getattr(ap, 'NATK_SHAPE', False) else ()):   # patch_natkshape1215
            if _k not in lat_init_keys:
                lat[_k] = jnp.asarray(0.0)
    if dict(getattr(ap, '_LK', {}) or {}).get('family') == 'continental':   # learnk: start at the base kernels (q at the base mean)
        from jax.scipy.special import gammaln as _gl
        _LKc = ap._LK; _bp = _LKc.get('mean_prior', dict(juv=dict(lo=50.0, hi=400.0), ad=dict(lo=30.0, hi=200.0)))
        for _k in ('juv', 'ad'):
            _a0, _b0 = map(float, _LKc['base'][_k]); _m0 = _b0 * float(np.exp(_gl(2.0 / _a0) - _gl(1.0 / _a0)))
            if f'lk_q_{_k}' not in lat_init_keys:
                lat[f'lk_q_{_k}'] = jnp.asarray((_m0 - float(_bp[_k]['lo'])) / (float(_bp[_k]['hi']) - float(_bp[_k]['lo'])))
            if f'lk_shape_z_{_k}' not in lat_init_keys:
                lat[f'lk_shape_z_{_k}'] = jnp.asarray(0.0)
            _sp = dict(_LKc.get('shape_prior') or {}).get(_k)   # shapefat 11-15: bounded shape prior starts at the base shape
            if _sp is not None and f'lk_shape_q_{_k}' not in lat_init_keys:
                lat[f'lk_shape_q_{_k}'] = jnp.asarray((_a0 - float(_sp['lo'])) / (float(_sp['hi']) - float(_sp['lo'])))
    if getattr(ap, 'NATIVE_LEAVE', False):   # code_nleave 11-20: native-core leaving sites start at native_leave.init
        lat.pop('native_departure_r', None)
        for _k, _v0 in zip(('juv', 'ad'), ap._NLV.get('init', [0.2, 0.1])):
            if f'native_leave_{_k}' not in lat_init_keys:
                lat[f'native_leave_{_k}'] = jnp.asarray(float(_v0))
        print(json.dumps(dict(stage='native_leave_init', init=[float(lat['native_leave_juv']), float(lat['native_leave_ad'])])), flush=True)
        if ap._NLV.get('else_param') == 'leave':   # code_nleave 11-20: sampled outside leaving replaces the departure level site
            for _k, _v0 in zip(('juv', 'ad'), ap._NLV.get('else_init', [0.13, 0.13])):
                if ap._NLV.get(f'else_{_k}') is None:
                    continue
                lat.pop(f'depf_q_{_k}_c', None)
                if f'else_leave_{_k}' not in lat_init_keys:
                    lat[f'else_leave_{_k}'] = jnp.asarray(float(_v0))
            print(json.dumps(dict(stage='else_leave_init', init={k: float(v) for k, v in lat.items() if k.startswith('else_leave_')})), flush=True)
    elif getattr(ap, '_NATDEP', {}).get('pinned') is None and getattr(ap, '_NATDEP', {}).get('init') is not None:   # nucal: free nu start
        if a.nu_resume and 'native_departure_r' in lat_init_keys:   # reload fix 11-16: keep the init's fitted nu
            print(json.dumps(dict(stage='nu_init', nu=float(lat['native_departure_r']), resumed=True)), flush=True)
        else:
            lat['native_departure_r'] = jnp.asarray(float(ap._NATDEP['init']))
            print(json.dumps(dict(stage='nu_init', nu=float(ap._NATDEP['init']), resumed=False)), flush=True)
    if getattr(ap, 'DEPC_SJ_FREE', False) and 'juv_departure_logmult' not in lat_init_keys:   # code_dep: free s_j start
        lat['juv_departure_logmult'] = jnp.asarray(float(np.log(max(float(ap._DEPC.get('init', ap._DEPC.get('s_j', 2.0))), 1.0 + 1e-6))))
        print(json.dumps(dict(stage='sj_init', s_j=float(np.exp(lat['juv_departure_logmult'])))), flush=True)
    if dict(ap._POP_SPEC.get("natal_away") or {}).get("enabled"):   # code_mv: away/own reporting ratio starts at 1 (log k = 0)
        for _ak in ("juv", "ad"):
            if f"natal_away_q_{_ak}" not in lat_init_keys:
                lat[f"natal_away_q_{_ak}"] = jnp.asarray(.5)
    _RHc = dict(ap._POP_SPEC.get("report_hyde") or {})
    if _RHc.get("enabled"):   # code_mv: reporting slopes start at their init (default 0 = the old reporting)
        for _nm in ("bbl", "natal"):
            _v = _RHc.get(_nm, 0.0)
            if isinstance(_v, dict) and _v.get("beta") is not None and f"rh_q_{_nm}" not in lat_init_keys:
                _lo, _hi = float(_v.get("lo", -1.0)), float(_v.get("hi", 2.0))
                lat[f"rh_q_{_nm}"] = jnp.asarray((float(_v.get("init", 0.0)) - _lo) / (_hi - _lo))
        if getattr(ap, 'RH_ONE', False):   # patch_pars2: the one slope starts like a missing rh_q_bbl (config init), unless resumed
            _v = _RHc.get("bbl", 0.0); _lo, _hi = float(_v.get("lo", -1.0)), float(_v.get("hi", 2.0))
            if 'rh_q_report' not in lat_init_keys:
                lat['rh_q_report'] = jnp.asarray((float(_v.get("init", 0.0)) - _lo) / (_hi - _lo))
            print(json.dumps(dict(stage='rh_one_init', q=float(lat['rh_q_report']), slope=_lo + (_hi - _lo) * float(lat['rh_q_report']),
                                  resumed='rh_q_report' in lat_init_keys)), flush=True)
    if getattr(ap, '_NEST_MEAN_DEAD', ()):   # patch_pars2 HOUFIN_DROP_DEAD: verify the dropped nest mean columns never reach a count row
        _Xn = np.asarray(sb.data['nest_X']); _wc = np.asarray(sb.data['nest_w_cnt']) > 0
        _bad = [int(i) for i in ap._NEST_MEAN_DEAD if np.any(_Xn[_wc][:, i] != 0)]
        if _bad:
            raise SystemExit(f'REFUSE (HOUFIN_DROP_DEAD): nest_mean_delta columns {_bad} have count rows')
        _lv = [i for i in range(_Xn.shape[-1]) if i not in ap._NEST_MEAN_DEAD]
        if 'nest_mean_delta_live' not in lat_init_keys and 'nest_mean_delta' in lat_init_keys:
            lat['nest_mean_delta_live'] = jnp.asarray(np.asarray(lat['nest_mean_delta'])[_lv])
        print(json.dumps(dict(stage='drop_dead_nest', dead_cols=list(ap._NEST_MEAN_DEAD), count_rows=int(_wc.sum()),
                              init=[float(v) for v in np.asarray(lat['nest_mean_delta_live'])])), flush=True)
    from src.model import age_forward as _afm
    if _afm.DEPF_ON:   # code_mv: learned departure-form parameters start at their config init (q = (init - lo) / (hi - lo))
        for _ak, _f, _d in (('juv', _afm.DEPF_JUV, _afm._DEPF_JD), ('ad', _afm.DEPF_AD, _afm._DEPF_AD)):
            for _nm in _afm.DEPF_SLOTS[_f]:
                _v = _d.get(_nm)
                if isinstance(_v, dict) and _v.get('beta') is not None and f'depf_q_{_ak}_{_nm}' not in lat_init_keys:
                    _lo, _hi = float(_v.get('lo', 0.0)), float(_v.get('hi', 1.0))
                    lat[f'depf_q_{_ak}_{_nm}'] = jnp.asarray(min(max((float(_v['init']) - _lo) / (_hi - _lo), 1e-4), 1 - 1e-4))
        print(json.dumps(dict(stage='depf_init', juv=_afm.DEPF_JUV, ad=_afm.DEPF_AD, pinned_or_init=_afm.depf_pinned_vec())), flush=True)
    n_route = int(np.asarray(lat['observer_route_eps']).size)
    lat['observer_route_eps'] = jnp.zeros(n_route)          # the model sees no route effect; the Laplace term supplies it
    tr = handlers.trace(handlers.seed(handlers.substitute(ap.build_model_2d, data=lat), a.seed)).get_trace(data=sb.data, prior_scale=1.)
    s = tr['obs']
    print(json.dumps(dict(stage='obs_site', keys=sorted(s.keys()), has_mask=s.get('mask') is not None,
                          has_scale=s.get('scale') is not None)), flush=True)
    excluded = (['dispersal_logit_intercept', 'dispersal_logit_slope']
                if ap.VEIT_DEPARTURE and not getattr(ap, 'DROP_DEAD', False) else [])   # patch_pars2: DROP_DEAD -> not sites at all
    fixed = [x for x in a.fix.split(',') if x]
    coords = MapCoordinates(tr, exclude=excluded + fixed + ['observer_route_eps'])
    del tr
    arrays, static = hc.split_data(sb.data)
    array_model = hc.array_model(ap.build_model_2d, static)

    y_np = np.asarray(sb.data['observed_results'], np.float64)
    w_np = np.asarray(sb.data['obs_weight'], np.float64) if sb.data.get('obs_weight') is not None else np.ones(y_np.shape)
    train = np.isfinite(w_np) & (w_np > 0) & np.isfinite(y_np)
    if a.drop_pseudozeros:
        _pz = np.asarray(sb.data['obs_obsroute_idx']) < 0
        print(json.dumps(dict(stage='drop_pseudozeros', rows=int((train & _pz).sum()))), flush=True)
        train = train & ~_pz
    if a.bbs_year_balance:   # time balance (user 2026-11-06): down-weight the well-observed modern years' route rows
        _yr = np.asarray(sb.years)[np.asarray(sb.data['obs_time_indices'])].astype(int)
        _rt = train & (np.asarray(sb.data['obs_obsroute_idx']) >= 0)
        _n = {int(v): int((_rt & (_yr == v)).sum()) for v in np.unique(_yr[_rt])}
        _ref = np.mean([_n[v] for v in range(1966, 1976) if v in _n])
        _mult = np.array([min(1.0, (_ref / max(_n.get(int(v), 1), 1)) ** a.bbs_year_balance) for v in _yr])
        w_np = np.where(_rt, w_np * _mult, w_np)
        print(json.dumps(dict(stage='bbs_year_balance', p=a.bbs_year_balance, n_ref=round(float(_ref), 1),
                              mult_by_decade={d: round(float(np.mean(_mult[_rt & (_yr >= d) & (_yr < d + 10)])), 3) for d in range(1966, 2026, 10)})), flush=True)
    w = jnp.asarray(np.where(train, w_np, 0.))              # training rows only (held-out rows weight 0, as the mask)
    y = jnp.asarray(np.where(train, y_np, 0.))              # weight-0 rows are made finite so 0 * l stays 0 in value AND gradient
    trn = jnp.asarray(train)
    print(json.dumps(dict(stage='rows', n=int(y_np.size), train=int(train.sum()), train_with_route=int((train & (np.asarray(sb.data['obs_obsroute_idx']) >= 0)).sum()))), flush=True)
    idx_np = np.asarray(sb.data['obs_obsroute_idx'])
    on = jnp.asarray(idx_np >= 0); idc = jnp.asarray(np.maximum(idx_np, 0))
    ywg = None
    if a.year_wiggle:   # region x year HIGH-PASS observation effect (overnight 2026-11-06; review hypothesis "eta 1 buys responsiveness")
        _yr = np.asarray(sb.years)[np.asarray(sb.data['obs_time_indices'])].astype(int)
        _lon = sb.lon[sb.lookup[np.asarray(sb.data['obs_rows']), np.asarray(sb.data['obs_cols'])]]
        _reg = np.where(_lon < -100, 0, np.where(_lon < -95, 1, 2))
        _Y = np.arange(1966, 2026); _k = np.arange(1966, 2026 + a.year_wiggle_knot, a.year_wiggle_knot)
        _B = np.maximum(0., 1. - np.abs(_Y[:, None] - _k[None, :]) / a.year_wiggle_knot)   # hats (sum to 1: constant included)
        _Q = np.eye(_Y.size) - _B @ np.linalg.pinv(_B)                                        # removes anything smooth at the knot scale
        _yi = np.clip(_yr - 1966, 0, _Y.size - 1); _act = train & (idx_np >= 0) & (_yr >= 1966)
        ywg = dict(Q=jnp.asarray(_Q), reg=jnp.asarray(_reg), yi=jnp.asarray(_yi), act=jnp.asarray(_act), nY=_Y.size, n=3 * _Y.size + 1)
        print(json.dumps(dict(stage='year_wiggle', hn_scale=a.year_wiggle, knot=a.year_wiggle_knot, rows=int(_act.sum()),
                              highpass_rank=int(round(np.trace(_Q))))), flush=True)

    def wiggle(xw):   # xw = [z (3 x nY), log s]; E = s * z Q^T (rows: regions); cost = .5|z|^2 + HalfNormal(s) with the log-s Jacobian
        z = jnp.reshape(xw[:-1], (3, ywg['nY'])); s = jnp.exp(xw[-1])
        E = s * z @ ywg['Q'].T
        return E, .5 * jnp.sum(z ** 2) + .5 * (s / a.year_wiggle) ** 2 - xw[-1]
    kappa_on = bool(ap._OBS_SPEC.get('conc_density_power'))
    pres = None
    if a.cbc_presence:   # PRESENCE-ONLY (user 2026-11-05): absences ignored (effort unknown); a positive circle-year proves presence
        c = np.load(a.cbc_presence)
        posm = (c['cbc_count'] > 0) & (np.asarray(sb.years)[c['cbc_t']] <= 1965)
        ci = c['cbc_circle'][posm]; src = c['cbc_source_idx'][ci]
        wu = np.where(src >= 0, np.maximum(c['cbc_w_local'][ci], c['cbc_w_seasonal'][ci]), 0.)   # local U 300 km SW seasonal allowance
        pres = dict(t=jnp.asarray(c['cbc_t'][posm]), src=jnp.asarray(np.maximum(src, 0)), w=jnp.asarray(wu),
                    rows=jnp.asarray(np.asarray(sb.data['land_rows'])), cols=jnp.asarray(np.asarray(sb.data['land_cols'])),
                    scale=float(sb.data['pop_scalar']), n=int(posm.sum()))
        print(json.dumps(dict(stage='cbc_presence', n_positive_circle_years=pres['n'], k=a.presence_k)), flush=True)
    estab = None
    if a.establishment_dates:   # ESTABLISHMENT WINDOWS (user 2026-11-06): dimensionless, not mu-linear; two-sided
        ze = np.load(a.establishment_dates); yl = list(map(int, np.asarray(sb.years)))
        ti = lambda y: yl.index(int(y)) if int(y) in yl else -1
        estab = dict(rows=jnp.asarray(ze['rows']), cols=jnp.asarray(ze['cols']), mask=jnp.asarray(ze['mask']),
                     t_lo=jnp.asarray([ti(o - 1) if o > 0 else -1 for o in ze['occ']]), t_hi=jnp.asarray([ti(b) for b in ze['breed']]),
                     has_lo=jnp.asarray([1. if (o > 0 and ti(o - 1) >= 0) else 0. for o in ze['occ']]), names=[str(x) for x in ze['names']])
        print(json.dumps(dict(stage='establishment', states=estab['names'], theta=a.estab_theta, tau=a.estab_tau)), flush=True)
    crate = None
    if a.cbc_rate:   # CBC RATE term (FINAL-MODEL ROUND 2026-11-06): within-circle rate of increase; level absorbed by s
        zc = np.load(a.cbc_rate)
        crate = dict(t=jnp.asarray(zc['t']), c=jnp.asarray(zc['circle']), y=jnp.asarray(zc['count'], float), le=jnp.asarray(zc['log_effort']),
                     src=jnp.asarray(zc['src']), w=jnp.asarray(zc['w']), n=int(zc['circle'].max()) + 1,
                     rows=jnp.asarray(np.asarray(sb.data['land_rows'])), cols=jnp.asarray(np.asarray(sb.data['land_cols'])),
                     scale=float(sb.data['pop_scalar']))
        print(json.dumps(dict(stage='cbc_rate', rows=int(zc['t'].size), circles=crate['n'], positives=int((zc['count'] > 0).sum()))), flush=True)
    ccnt = None
    if a.cbc_counts:   # CBC COUNT likelihood (user 2026-11-07): effort-aware, circle effects integrated out (Laplace), two modes
        zc = np.load(a.cbc_counts); _yrs = np.asarray(sb.years).astype(int)[zc['cbc_t']]
        keep = (_yrs <= 1965) & ((np.asarray(zc['cbc_train']) > 0) | bool(a.cbc_include_holdout))
        rec = np.asarray(zc['cbc_effort_missing']) == 0; le_raw = np.asarray(zc['cbc_log_effort'], float); yc = np.asarray(zc['cbc_count'], float)
        rk = keep & rec
        if a.cbc_holdout_score:   # code_diag scorer: effort trend from the training rows (rk above), likelihood on train + held-out rows
            if a.cbc_include_holdout:
                raise ValueError('--cbc_holdout_score: drop --cbc_include_holdout')
            _ho = (_yrs <= 1965) & (np.asarray(zc['cbc_train']) == 0); keep = keep | _ho
            _ctr = np.asarray(zc['cbc_circle'])
            print(json.dumps(dict(stage='cbc_holdout_score', heldout_rows=int(_ho.sum()), heldout_circles=int(np.unique(_ctr[_ho]).size),
                                  heldout_circles_with_train_rows=int(np.intersect1d(_ctr[_ho], _ctr[(_yrs <= 1965) & (np.asarray(zc['cbc_train']) > 0)]).size),
                                  rows_scored=int(keep.sum()))), flush=True)
        _kn = np.array([1920., 1930., 1940., 1950., 1960., 1966.])

        def _basis(yy):
            yy = np.clip(np.asarray(yy, float), _kn[0], _kn[-1])
            return np.maximum(0., 1. - np.abs(yy[:, None] - _kn[None, :]) / 10.)
        _coef, *_ = np.linalg.lstsq(_basis(_yrs[rk]), le_raw[rk], rcond=None)
        m_t = _basis(_yrs) @ _coef; tau = float(np.std(le_raw[rk] - m_t[rk]))
        circ = np.asarray(zc['cbc_circle'])
        if a.cbc_count_mode == 'era':
            cnt = keep & ((rec & (_yrs >= 1940)) | (~rec & (_yrs >= 1950)))
            le = le_raw.copy(); v = np.zeros_like(le)
            for i in np.flatnonzero(cnt & ~rec):   # circle median of recorded log effort (1940-65), else the year trend
                o = rk & (circ == circ[i]) & (_yrs >= 1940)
                le[i] = np.median(le_raw[o]) if o.any() else m_t[i]
            prs = keep & ~cnt & (yc > 0)          # presence-only rows: pre-1940 positives and 1940s positives without effort
        else:
            cnt = keep; le = np.where(rec, le_raw, m_t); v = np.where(rec, 0., tau ** 2); prs = np.zeros_like(keep)
        _fp = {}
        for _c, _y, _n in zip(circ, _yrs, yc):   # first year each circle recorded the species (<= 1965, any row)
            if _n > 0 and _y <= 1965:
                _fp[_c] = min(_fp.get(_c, 9999), _y)
        _dt = np.array([max(y_ - _fp.get(c_, 9999), 0) for c_, y_ in zip(circ, _yrs)], float)
        gdrift = 1. - np.exp(-_dt / 10.)
        ci = circ[cnt]; uc, cidx = np.unique(ci, return_inverse=True)
        src = zc['cbc_source_idx'][ci]; wu = np.where(src >= 0, np.maximum(zc['cbc_w_local'][ci], zc['cbc_w_seasonal'][ci]), 0.)
        ccnt = dict(g=jnp.asarray(gdrift[cnt]), npar=4 if a.cbc_winter_drift else 3,
                    t=jnp.asarray(zc['cbc_t'][cnt]), c=jnp.asarray(cidx), y=jnp.asarray(yc[cnt]), le=jnp.asarray(le[cnt]),
                    v=jnp.asarray(v[cnt]), src=jnp.asarray(np.maximum(src, 0)), w=jnp.asarray(wu), n=int(uc.size),
                    rows=jnp.asarray(np.asarray(sb.data['land_rows'])), cols=jnp.asarray(np.asarray(sb.data['land_cols'])),
                    scale=float(sb.data['pop_scalar']))
        if prs.any() and pres is None:   # era mode supplies its own presence-only rows
            ci2 = circ[prs]; src2 = zc['cbc_source_idx'][ci2]
            pres = dict(t=jnp.asarray(zc['cbc_t'][prs]), src=jnp.asarray(np.maximum(src2, 0)),
                        w=jnp.asarray(np.where(src2 >= 0, np.maximum(zc['cbc_w_local'][ci2], zc['cbc_w_seasonal'][ci2]), 0.)),
                        rows=jnp.asarray(np.asarray(sb.data['land_rows'])), cols=jnp.asarray(np.asarray(sb.data['land_cols'])),
                        scale=float(sb.data['pop_scalar']), n=int(prs.sum()))
        print(json.dumps(dict(stage='cbc_counts', mode=a.cbc_count_mode, count_rows=int(cnt.sum()), zeros=int((cnt & (yc == 0)).sum()),
                              imputed_or_latent=int((cnt & ~rec).sum()), presence_rows=int(prs.sum()), circles=ccnt['n'],
                              effort_trend=[round(float(x), 3) for x in _coef], tau=round(tau, 3))), flush=True)
        if a.cbc_source == 'bbl':   # BBL-anchored winter source model (cbc_obs.py, lever-probe subagent; no free parameters)
            import cbc_obs, pandas as pd
            _pp = pd.read_csv(a.cbc_bbl_pairs)
            _par = {k: dict(v) for k, v in cbc_obs.BBL.items()}
            _par['east']['kappa'] = float(cbc_obs.kappa_from_bearings(_pp[(_pp.lon_dd_s > -95) & (_pp.km > 80)].bear.values))
            _W, _ = cbc_obs.build_source_matrix(dict(cbc_source_idx=zc['cbc_source_idx'], cbc_w_local=zc['cbc_w_local']), sb.latd, sb.lon, params=_par)
            ccnt['W'] = jnp.asarray(np.asarray(_W, np.float64)); ccnt['circ_row'] = jnp.asarray(circ[cnt])
            print(json.dumps(dict(stage='cbc_source_bbl', kappa_east=_par['east']['kappa'], W_shape=list(_W.shape))), flush=True)
        if a.cbc_drift == 'lin':     # global detection drift per decade (nuisance gam ~ N(0,1)) in the existing gam slot
            ccnt['g'] = jnp.asarray((_yrs[cnt] - 1940.) / 10.); ccnt['npar'] = 4
        # 2026-11-10 (audit A5-5): the circle-effect SD tau is FREE, log tau ~ N(0, 1) (was fixed at 1; the early-CBC predictive
        # tail was far too light). One more slot, LAST in the CBC block; the prior is on log tau itself, so no Jacobian.
        ccnt['has_gam'] = ccnt['npar'] == 4; ccnt['npar'] += 1
        # code_mv 2026-11-13 (user-approved; AUDIT_NUISANCE_TERMS rows 1-2): population_model.cbc_detection
        #   drift_fixed_per_decade: the detection drift is FIXED at this value (the all-species CBC trend on the same rows) instead
        #     of free; needs --cbc_drift lin (g = (year - 1940) / 10). Its slot stays in the parameter vector (resume layout) unused.
        #   tau_halfnormal_scale: circle-effect SD tau stays free with a half-normal(scale) prior on tau (+ the log-tau Jacobian)
        #     replacing log tau ~ N(0, 1).
        _CD = dict(ap._POP_SPEC.get("cbc_detection") or {})
        ccnt['gam_fixed'] = None if _CD.get('drift_fixed_per_decade') is None else float(_CD['drift_fixed_per_decade'])
        ccnt['tau_hn'] = None if _CD.get('tau_halfnormal_scale') is None else float(_CD['tau_halfnormal_scale'])
        if ccnt['gam_fixed'] is not None and not (a.cbc_drift == 'lin' and ccnt['has_gam']):
            raise ValueError("cbc_detection.drift_fixed_per_decade needs --cbc_drift lin")
        if _CD:
            print(json.dumps(dict(stage='cbc_detection', drift_fixed=ccnt['gam_fixed'], tau_halfnormal_scale=ccnt['tau_hn'])), flush=True)

    _DUMP = {}; a._dump = _DUMP   # --curv_dump: arrays stashed by cbc_count_cost during an eager parts() call

    def cbc_count_cost(trace, cc):   # NB with circle effects (Laplace); missing-effort rows: lognormal noise moment-matched into phi
        s_, pw, lphi = cc[0], cc[1], cc[2]; ph0 = jnp.exp(lphi)
        Nl = (trace['Na_grid']['value'] + trace['Nj_grid']['value'])[:, ccnt['rows'], ccnt['cols']] * ccnt['scale']
        if 'W' in ccnt:   # --cbc_source bbl: A_row = sum_j N[t_row, j] W[circle_row, j]
            A = jnp.sum(Nl[ccnt['t']] * ccnt['W'][ccnt['circ_row']], axis=1)
        else:
            A = jnp.sum(Nl[ccnt['t'][:, None], ccnt['src']] * ccnt['w'], axis=1)
        vv = pw ** 2 * ccnt['v']
        gam = cc[3] if ccnt['has_gam'] else 0.
        if ccnt.get('gam_fixed') is not None:   # cbc_detection: fixed all-species drift (slot cc[3] unused)
            gam = ccnt['gam_fixed']
        ltau = cc[-1]; tau = jnp.exp(ltau)
        base = s_ + gam * ccnt['g'] + pw * ccnt['le'] + .5 * vv + jnp.log(_sk_floor(A, 1e-12))
        ph = 1. / ((1. + 1. / ph0) * jnp.exp(vv) - 1.)          # Var = mu + mu^2 [(1 + 1/phi) e^v - 1]
        yy = ccnt['y']; ci_ = ccnt['c']; nc = ccnt['n']

        def ll(u):
            mu = jnp.exp(base + u)
            return (gammaln(yy + ph) - gammaln(ph) - gammaln(yy + 1.) + ph * (jnp.log(ph) - jnp.log(ph + mu))
                    + yy * (jnp.log(mu) - jnp.log(ph + mu)))
        f = lambda u: jnp.sum(ll(u)); d1 = jax.grad(f); d2 = lambda u: jax.jvp(d1, (u,), (jnp.ones_like(u),))[1]
        seg = lambda q: jax.ops.segment_sum(q, ci_, num_segments=nc)

        def step(c, _):   # circle effect u = tau c, c ~ N(0, 1)
            u = tau * c[ci_]; g = tau * seg(d1(u)) - c; H = tau ** 2 * jnp.maximum(-seg(d2(u)), 0.) + 1.
            return c + jnp.clip(g / H, -1., 1.), None
        # 2026-11-09: the inner solve's iteration count is a flag (default 40 = unchanged). The curvature profile found one-sided
        # jumps of ~1 nat in cbc_count_nll a fraction of a whitened sd from the mode; an under-converged clipped Newton makes
        # the circle effects (and so the Laplace nll) piecewise-smooth in the outer parameters.
        c, _ = jax.lax.scan(step, jnp.zeros(nc), None, length=int(a.cbc_inner_iters))
        H = tau ** 2 * jnp.maximum(-seg(d2(tau * c[ci_])), 0.)
        nll = -f(tau * c[ci_]) + .5 * jnp.sum(c ** 2) + .5 * jnp.sum(jnp.log1p(H))
        if a.curv_dump:   # diagnostic only (run_curv evaluates parts EAGERLY in dump mode, so these are concrete arrays)
            _DUMP.update(cbc_A=A, cbc_ll=ll(tau * c[ci_]), cbc_c=tau * c, cbc_y=yy, cbc_ci=ci_, cbc_t=ccnt['t'],
                         cbc_circ=ccnt.get('circ_row', ci_), N_land=Nl)
        if ccnt.get('gam_fixed') is None and ccnt.get('tau_hn') is None:
            prior = .5 * ((pw - .6) / .3) ** 2 + .5 * lphi ** 2 + .5 * (s_ / 5.) ** 2 + .5 * gam ** 2 + .5 * ltau ** 2
        else:   # cbc_detection: no prior on a fixed drift; half-normal on tau with the log-tau Jacobian when set
            prior = (.5 * ((pw - .6) / .3) ** 2 + .5 * lphi ** 2 + .5 * (s_ / 5.) ** 2
                     + (.5 * gam ** 2 if ccnt.get('gam_fixed') is None else 0.)
                     + (.5 * ltau ** 2 if ccnt.get('tau_hn') is None else .5 * (tau / ccnt['tau_hn']) ** 2 - ltau))
        return nll + prior, nll

    def cbc_rate_cost(trace, cb):
        s, pw, lphi = cb[0], cb[1], cb[2]; ph = jnp.exp(lphi)
        Nl = (trace['Na_grid']['value'] + trace['Nj_grid']['value'])[:, crate['rows'], crate['cols']] * crate['scale']
        A = jnp.sum(Nl[crate['t'][:, None], crate['src'][crate['c']]] * crate['w'][crate['c']], axis=1)
        base = s + pw * crate['le'] + jnp.log(_sk_floor(A, 1e-12)); yy = crate['y']; ci_ = crate['c']; nc = crate['n']

        def ll(u):
            mu = jnp.exp(base + u)
            return gammaln(yy + ph) - gammaln(ph) - gammaln(yy + 1.) + ph * (lphi - jnp.log(ph + mu)) + yy * (jnp.log(mu) - jnp.log(ph + mu))
        f = lambda u: jnp.sum(ll(u)); d1 = jax.grad(f); d2 = lambda u: jax.jvp(d1, (u,), (jnp.ones_like(u),))[1]
        seg = lambda v: jax.ops.segment_sum(v, ci_, num_segments=nc)

        def step(c, _):
            u = c[ci_]; g = seg(d1(u)) - c; H = jnp.maximum(-seg(d2(u)), 0.) + 1.
            return c + jnp.clip(g / H, -1., 1.), None
        c, _ = jax.lax.scan(step, jnp.zeros(nc), None, length=40)
        H = jnp.maximum(-seg(d2(c[ci_])), 0.)
        nll = -f(c[ci_]) + .5 * jnp.sum(c ** 2) + .5 * jnp.sum(jnp.log1p(H))
        prior = .5 * ((pw - .6) / .3) ** 2 + .5 * lphi ** 2 + .5 * (s / 5.) ** 2
        return nll + prior, nll
    dd = None
    if a.disease_depression or a.depression_drift:   # FINAL ROUND: Hochachka & Dhondt 2000 (PNAS 97:5303) Fig. 2
        _yl = np.asarray(sb.years).astype(int); _T = len(_yl)
        _on = np.asarray(sb.data['disease_onset'], float).ravel()                 # documented arrival, timestep units, per land cell
        _y = np.asarray(sb.data['observed_results'], float); _real = np.asarray(sb.data['obs_obsroute_idx']) >= 0
        _cell = sb.lookup[np.asarray(sb.data['obs_rows']), np.asarray(sb.data['obs_cols'])]; _ty = _yl[np.asarray(sb.data['obs_time_indices'])]
        _m = _real & (_cell >= 0) & (_ty >= 1990) & (_ty <= 1993) & np.isfinite(_y)
        _dens = np.bincount(_cell[_m], weights=_y[_m], minlength=len(sb.rows)) / np.maximum(np.bincount(_cell[_m], minlength=len(sb.rows)), 1)
        _east = sb.region['east'] & (np.bincount(_cell[_m], minlength=len(sb.rows)) > 0) & (_on > 0) & (_on < _T)
        _dense = _east & (_dens >= np.median(_dens[_east]))                        # H&D used blocks with sustained high abundance
        _ci = np.flatnonzero(_dense); _o = np.round(_on[_ci]).astype(int)
        _K = [1, 2, 3, 4, 5]; _tgt = np.log(np.array([.83, .55, .43, .49, .37]))   # Fig. 2 medians at whole years (read off the box plot)
        _late = (_yl >= 2010) & (_yl <= 2025)
        dd = dict(rows=jnp.asarray(np.asarray(sb.rows)[_ci]), cols=jnp.asarray(np.asarray(sb.cols)[_ci]),
                  tk=jnp.asarray(np.clip(_o[None, :] + np.array(_K)[:, None], 0, _T - 1)), tgt=jnp.asarray(_tgt),
                  late=jnp.asarray(np.flatnonzero(_late)), n=int(_ci.size))
        print(json.dumps(dict(stage='disease_depression', cells=dd['n'], onset_years=[int(_yl[min(max(v, 0), _T - 1)]) for v in np.unique(_o)][:8],
                              sd=a.disease_depression, drift_sd=a.depression_drift)), flush=True)
        DD_STASH = {}
        _orig_fwd = ap.forward_sim_age_structured

        def _fwd_cf(*aa, **kw):   # run the forward twice: as fitted, and with the epizootic's added mortality removed
            import inspect as _insp
            b = _insp.signature(_orig_fwd).bind(*aa, **kw); b.apply_defaults()
            out = _orig_fwd(*b.args, **b.kwargs)
            if b.arguments.get('disease_m_amp') is not None:
                k2 = dict(b.arguments); k2['disease_m_amp'] = jnp.zeros_like(k2['disease_m_amp'])
                DD_STASH['off'] = _orig_fwd(**k2)[0]; DD_STASH['on'] = out[0]
            return out
        ap.forward_sim_age_structured = _fwd_cf

    def depression_cost():
        on, off = DD_STASH['on'], DD_STASH['off']
        Non = on[dd['tk'], dd['rows'][None, :], dd['cols'][None, :]].sum(1); Noff = off[dd['tk'], dd['rows'][None, :], dd['cols'][None, :]].sum(1)
        lr = jnp.log(jnp.maximum(Non, 1e-30)) - jnp.log(jnp.maximum(Noff, 1e-30))       # (5,) log ratio by years since arrival
        c = 0.
        if a.disease_depression:
            c = c + .5 * jnp.sum(((lr - dd['tgt']) / a.disease_depression) ** 2)
        if a.depression_drift:
            Lon = on[dd['late']][:, dd['rows'], dd['cols']].sum(); Loff = off[dd['late']][:, dd['rows'], dd['cols']].sum()
            c = c + .5 * ((jnp.log(Lon / Loff) - lr[-1]) / a.depression_drift) ** 2
        return c, lr

    bbl = None
    if a.bbl:   # R83 port (Plan L C1)
        _bz = np.load(a.bbl); _yrs = np.asarray(sb.years); _K = int(_bz['K'])
        _k0 = int(_bz['k0']) if 'k0' in _bz.files else 0   # patch_bblk0
        if _k0 != int(os.environ.get('HOUFIN_BBL_K0', '0') == '1'):
            raise SystemExit(f'REFUSE: m-array k0={_k0} but HOUFIN_BBL_K0={os.environ.get("HOUFIN_BBL_K0", "0")}')
        _kv = np.arange(1 - _k0, _K + 1)                     # k = years after banding of each column
        _Y = _bz['by'][:, None] + _kv[None, :]
        assert _bz['m'].shape[1] == _kv.size, (_bz['m'].shape, _kv.size)
        # 2026-11-10 (audit A3-6 / A4-5): encounter year Y (Apr Y - Mar Y+1) holds the winter Y/Y+1, i.e. model step Y+1
        # (Sa[t] and the epizootic amplitude[t] act between summer t-1 and summer t). yidx_s indexes survival / amplitude
        # at Y+1 (clipped); yidx (Y) stays for the Hill density, N_Y = the pre-winter state of that same winter.
        bbl = dict(cell=jnp.asarray(_bz['cell']), yidx=jnp.asarray(np.clip(_Y - _yrs[0], 0, len(_yrs) - 1)),
                   yidx_s=jnp.asarray(np.clip(_Y + 1 - _yrs[0], 0, len(_yrs) - 1)),
                   valid=jnp.asarray(_Y <= min(_yrs[-1], a.bbl_until)), n=jnp.asarray(_bz['n'], float),
                   m=jnp.asarray(np.where(_Y <= a.bbl_until, _bz['m'], 0.), float),
                   ridx=jnp.asarray(_bz['grp'][:, None] * 4 + np.digitize(_Y, [1980, 1995, 2006])),
                   sel=jnp.asarray(np.asarray(sb.rows) * sb.Nx + np.asarray(sb.cols)), n_land=len(sb.rows))
        _BM = dict(ap._POP_SPEC.get("bbl_move") or {}); _RH = dict(ap._POP_SPEC.get("report_hyde") or {})
        bbl['move'] = bool(_BM.get('enabled', False)); bbl['p_zero'] = bool(_BM.get('p_zero', False))
        if _RH.get('enabled'):
            _hz = np.load(_RH['file']); _h = np.asarray(_hz['h'], np.float64)
            assert _h.shape == (len(_yrs), len(sb.rows)), _h.shape
            _hmed = float(np.median(_h[np.clip(_bz['by'] - _yrs[0], 0, len(_yrs) - 1), _bz['cell']]))
            bbl['hyde'] = jnp.asarray(_h - _hmed); bbl['h_med'] = _hmed
            print(json.dumps(dict(stage='report_hyde', file=_RH['file'], h_median_banding=_hmed)), flush=True)
        if bbl['move']:
            # movement-aware survival: targets = survival steps s (= Y + 1) of valid intervals; column k-1 (k = 1..K) needs
            # j = k + 1 dispersal steps (falls b .. Y) between banding (summer b) and the winter Y/Y+1 (capped at jmax).
            _vs = np.asarray(_Y <= min(_yrs[-1], a.bbl_until)); _sidx_abs = np.clip(_Y + 1 - _yrs[0], 0, len(_yrs) - 1)
            _ST = np.unique(_sidx_abs[_vs]); _pos = np.clip(np.searchsorted(_ST, _sidx_abs), 0, len(_ST) - 1)
            _jm = int(_BM.get('jmax', 13))
            bbl.update(ST=jnp.asarray(_ST), spos=jnp.asarray(_pos), jmax=_jm, ST_np=_ST,
                       jcap=jnp.asarray(np.broadcast_to(np.minimum(_kv + 1, _jm)[None, :], _Y.shape).copy()))
            print(json.dumps(dict(stage='bbl_move', targets=int(len(_ST)), jmax=_jm, p_zero=bbl['p_zero'])), flush=True)
        print(json.dumps(dict(stage='bbl', cohorts=int(_bz['n'].size), released=float(_bz['n'].sum()), recoveries=float(np.where(_Y <= a.bbl_until, _bz['m'], 0).sum()), until=a.bbl_until)), flush=True)
    saa = None
    if a.sa_anchor:
        _m, _s = map(float, a.sa_anchor.split(',')); _yl = np.asarray(sb.years)
        saa = dict(mu=_m, sd=_s, t=jnp.asarray(np.flatnonzero((_yl >= 1966) & (_yl <= 1993))),
                   c=jnp.asarray(np.flatnonzero(np.isfinite(sb.first_obs) & sb.region['east'])),
                   sel=jnp.asarray(np.asarray(sb.rows) * sb.Nx + np.asarray(sb.cols)), n_land=len(sb.rows))

    def _land_sa(trace, sel, n_land):
        X = jnp.reshape(trace['Sa_flat']['value'], (len(sb.years), -1))
        return X if X.shape[1] == n_land else X[:, sel]

    def _bbl_survival_field(trace, Sa, ST):
        """S at survival steps ST (nS,) on every land cell (bbl_cost's per-cohort S, field-wise)."""
        S = Sa[ST]; yn = jnp.clip(ST - 1, 0, len(sb.years) - 1)
        if a.bbl_disease and 'disease_m_grid' in trace:   # patch_discoh: the forward's own m_d at survival step ST
            S = S * (1. - trace['disease_m_grid']['value'][:, np.asarray(sb.rows), np.asarray(sb.cols)][ST])
        elif a.bbl_disease and 'disease_mortality_amp' in trace:
            amp = trace['disease_mortality_amp']['value']
            amp = amp if amp.shape[-1] == bbl['n_land'] else jnp.reshape(amp, (len(sb.years), -1))[:, bbl['sel']]
            Nt = (trace['Na_grid']['value'] + trace['Nj_grid']['value'])[:, np.asarray(sb.rows), np.asarray(sb.cols)]
            hn_ = trace['disease_hill_n']['value']; kh = trace['disease_k_half']['value']
            hn = jnp.power(jnp.maximum(Nt, 0.) + 1e-12, hn_)
            S = S * (1. - amp[ST] * (hn / (hn + kh ** hn_))[yn])
        if 'survival_dd_c' in trace:
            from src.model.density_regulation import crowding_argument
            _cs = jnp.reshape(trace['survival_dd_c']['value'], (len(sb.years), -1))
            _Kl = jnp.reshape(trace['K_flat']['value'], (len(sb.years), -1))
            if _cs.shape[1] != bbl['n_land']:
                _cs, _Kl = _cs[:, bbl['sel']], _Kl[:, bbl['sel']]
            _Nt = (trace['Na_grid']['value'] + trace['Nj_grid']['value'])[:, np.asarray(sb.rows), np.asarray(sb.cols)]
            S = S / (1. + _cs[ST] * crowding_argument(_Nt[yn] / jnp.maximum(_Kl[ST], 1e-12)))
        return jnp.clip(S, 1e-6, 1 - 1e-6)

    def _bbl_move_fields(trace, Sa, beta_m):
        """code_mv movement-aware m-array: per (cohort, interval) the survival S and E[(1 - S) f] averaged over where the
        model puts a banded adult: backward chain G <- (1 - p) G + p corr(G, adult kernel) / edge (the transpose of the
        forward's adult dispersal), applied j = k + 1 times (falls b .. Y; capped at jmax)."""
        from src.model import age_forward as _af
        T = len(sb.years); R_, C_ = np.asarray(sb.rows), np.asarray(sb.cols)
        ST = bbl['ST']
        Sf = _bbl_survival_field(trace, Sa, ST)                                         # (nS, NL)
        f = (jnp.ones_like(Sf) if beta_m is None
             else jnp.minimum(jnp.exp(beta_m * bbl['hyde'][jnp.clip(ST - 1, 0, T - 1)]), 100.))
        G = jnp.stack([Sf, (1. - Sf) * f], 1)                                          # (nS, 2, NL)
        if 'lk_ad_real' in trace:
            kf = jnp.fft.fft2(trace['lk_ad_real']['value'][0]); edge = trace['lk_ad_edge']['value'][0]
        else:
            kf = jnp.asarray(sb.data['adult_fft_kernel']); edge = jnp.asarray(sb.data['adult_edge_correction'])
        Ly, Lx = kf.shape[-2:]; edge_l = jnp.asarray(edge)[R_, C_]
        A_ = trace['Na_grid']['value'][:, R_, C_]; K_ = jnp.reshape(trace['K_flat']['value'], (T, -1))
        K_ = K_ if K_.shape[1] == len(R_) else K_[:, bbl['sel']]
        Aprev = jnp.concatenate([A_[:1] * 0., A_[:-1]], 0)                             # breeders A(t-1) at step t
        x = Aprev / jnp.maximum(K_, 1e-6)
        if _af.DEPF_ON:
            _pv = trace['depf_vec']['value'] if 'depf_vec' in trace else jnp.asarray(_af.depf_pinned_vec())
            _u = (_af.depf_unmated(Aprev, K_, trace['allee_gamma']['value'], bool(getattr(ap, 'ALLEE_RELATIVE', False)))
                  if _af.DEPF_AD == 'ushape' else None)
            pa = _af.depf_p(_af.DEPF_AD, x, _pv[2], _pv[3], _u)
        else:
            pa = jnp.clip(x - jax.nn.softplus(10.0 * (x - 1.0)) / 10.0, 1e-6, 1.0)
        if 'native_departure_r' in trace or 'native_nu_ad' in trace:
            _w = jnp.asarray(ap.native_departure_weight_grid(sb.data['initpop_latent'])[R_, C_])   # code_nleave 11-20
            _pa_raw_dl = pa   # patch_deplogit
            pa = pa * (1. - trace['native_nu_ad' if 'native_nu_ad' in trace else 'native_departure_r']['value'] * _w)
            if getattr(_af, 'DEP_NATIVE_ALT', False) and _af.DEPF_ON:   # patch_deplogit
                pa = _af.dep_native(_pa_raw_dl, (1. - trace['native_nu_ad' if 'native_nu_ad' in trace else 'native_departure_r']['value'] * _w), _af.DEPF_AD, _pv[2], _pv[3])
        if getattr(_af, 'DEP_CAP', False) and _af.DEPF_ON: pa = _af.dep_cap(pa)   # patch_depcap
        if bbl.get('p_zero'):
            pa = pa * 0.
        def corr(Gl, kf_=None):   # (nS, 2, NL) -> sum_y K(y - x) G(y) at land x
            kf_ = kf if kf_ is None else kf_
            g = jnp.zeros(Gl.shape[:2] + (Ly, Lx), Gl.dtype).at[:, :, R_, C_].set(Gl)
            return jnp.real(jnp.fft.ifft2(jnp.fft.fft2(g) * jnp.conj(kf_)))[:, :, R_, C_]
        Gm = None
        import natal_lik as _NLbs   # bandsettle 2026-12-02 (default off): transpose of the forward's settlement in the chain
        _bso = _NLbs.band_settle_on('bbl')
        if _bso:
            _Ny, _Nx = jnp.asarray(edge).shape[-2:]
            _bsc = _NLbs.band_settle_ctx(K_, jnp.asarray(R_), jnp.asarray(C_), _Ny, _Nx)
        def _gm_build(_QK, kf, _JK):   # patch_natk: the first-step piece fields for one kernel set
            Gm = None
            if _QK in trace:
                # code_mv adult journey (population_model.adult_journey, as age_forward): an adult that moves in the survival
                # step's own dispersal (j = 1) survives at S x Qa_k / Sa at its destination (the forward's arrivals x Qa_k / Sa,
                # then x the year's adult survival incl. disease / density brake), k = the adult kernel's piece split by the
                # juvenile memberships; stayers and earlier moves (j >= 2, location only) unchanged.
                if _JK in trace:
                    jsf = jnp.fft.fft2(trace[_JK]['value'])
                else:
                    jsf = jnp.asarray(sb.data['juvenile_fft_kernel_stack'])
                pf = _af.adult_journey_pieces_fft(jsf, kf)                                     # (K, Ly, Lx)
                Qa = jnp.reshape(trace[_QK]['value'], (T, -1, pf.shape[0]))
                Qa = Qa if Qa.shape[1] == len(R_) else Qa[:, bbl['sel']]
                Sm = jnp.clip(Sf[:, None, :] * jnp.moveaxis(Qa[ST], -1, 1)
                              / jnp.maximum(_land_sa(trace, bbl['sel'], bbl['n_land'])[ST][:, None, :], 1e-6), 1e-6, 1 - 1e-6)
                Gm = (pf, jnp.stack([Sm, (1. - Sm) * f[:, None, :]], 2))                                  # (nS, K, 2, NL)
                if _bso:   # survival Qa_k / Sa at the LANDING cell y x S (incl. disease / brake) at the SETTLED cell z; deaths
                           # reported with f at z: E_z|y[(S_z, (1 - r_k(y) S_z) f_z)] = (r_k S^T S, S^T f - r_k S^T (S f))
                    _t1 = jnp.clip(ST, 1, T - 1); _w1, _S1 = _bsc[0][_t1], _bsc[1][_t1]                     # (nS, NL)
                    _rk = jnp.moveaxis(Qa[ST], -1, 1) / jnp.maximum(_land_sa(trace, bbl['sel'], bbl['n_land'])[ST][:, None, :], 1e-6)
                    _TS = _NLbs.band_settle_T(Sf, _w1, _S1, _bsc)[:, None, :]
                    _Tf = _NLbs.band_settle_T(f * jnp.ones_like(Sf), _w1, _S1, _bsc)[:, None, :]
                    _TSf = _NLbs.band_settle_T(Sf * f, _w1, _S1, _bsc)[:, None, :]
                    _Sm = jnp.clip(_rk * _TS, 1e-6, 1 - 1e-6)
                    Gm = (pf, jnp.stack([_Sm, jnp.maximum(_Tf - _rk * _TSf, 1e-6 * _Tf)], 2))
                    if _NLbs.band_pp_on('bbl'):   # refitfix merge: option b -- survival Qa_k/Sa x S read at the SETTLED cell, per piece
                        _w1k, _S1k = _w1[:, None, :], _S1[:, None, :]
                        _TSk = _NLbs.band_settle_T(_rk * Sf[:, None, :], _w1k, _S1k, _bsc)
                        _TSfk = _NLbs.band_settle_T(_rk * (Sf * f)[:, None, :], _w1k, _S1k, _bsc)
                        Gm = (pf, jnp.stack([jnp.clip(_TSk, 1e-6, 1 - 1e-6), jnp.maximum(_Tf - _TSfk, 1e-6 * _Tf)], 2))
            return Gm
        Gm = _gm_build('Qa_flat', kf, 'lk_juv_real')
        _natk = 'Qa_flat_n' in trace
        Gm_n = None
        if _natk:   # patch_natk: native set for the iota(origin) share of each move
            kf_n = jnp.fft.fft2(trace['lk_ad_real_n']['value'][0]); edge_nl = jnp.asarray(trace['lk_ad_edge_n']['value'][0])[R_, C_]
            _iot = jnp.asarray(ap.native_departure_weight_grid(sb.data['initpop_latent'])[R_, C_])
            Gm_n = _gm_build('Qa_flat_n', kf_n, 'lk_juv_real_n')
        _G0 = G
        out = []
        _psiA = (os.environ.get('HOUFIN_PSI_ANNUAL', '0') == '1') and ('res_frac_grid' in trace)   # B1 (12-08)
        for j in range(1, bbl['jmax'] + 1):
            t = jnp.clip(ST - j + 1, 1, T - 1); p = pa[t][:, None, :]                        # (nS, 1, NL)
            if _psiA and j >= 2:   # B1: after a mobile year the bird is resident (stay-put value G0) w.p. psi
                _ps = trace['adult_res_rho']['value']
                G = _ps * _G0 + (1. - _ps) * G
            if j == 1 and Gm is not None:
                mv = sum(corr(Gm[1][:, k], Gm[0][k]) for k in range(Gm[0].shape[0]))
                if _natk:   # patch_natk: origin share (1 - iota) introduced, iota native
                    G = (1. - p) * G + p * ((1. - _iot) * mv / (edge_l + 1e-6)
                                            + _iot * sum(corr(Gm_n[1][:, k], Gm_n[0][k]) for k in range(Gm_n[0].shape[0])) / (edge_nl + 1e-6))
                else:
                    G = (1. - p) * G + p * mv / (edge_l + 1e-6)
            elif _bso:   # bandsettle: movers settle after landing -> value at landing y = S^T G (weights K_t, year t)
                _GT = _NLbs.band_settle_T(G, _bsc[0][t][:, None, :], _bsc[1][t][:, None, :], _bsc)
                if _natk:
                    G = (1. - p) * G + p * ((1. - _iot) * corr(_GT) / (edge_l + 1e-6) + _iot * corr(_GT, kf_n) / (edge_nl + 1e-6))
                else:
                    G = (1. - p) * G + p * corr(_GT) / (edge_l + 1e-6)
            else:
                if _natk:
                    G = (1. - p) * G + p * ((1. - _iot) * corr(G) / (edge_l + 1e-6) + _iot * corr(G, kf_n) / (edge_nl + 1e-6))
                else:
                    G = (1. - p) * G + p * corr(G) / (edge_l + 1e-6)
            out.append(G)
        Cst = jnp.stack(out)                                                            # (jmax, nS, 2, NL)
        if 'res_frac_grid' in trace:   # residents (patch_adult_res): a resident banded adult never moves -> stay-put value
            if os.environ.get('HOUFIN_BBL_RESYEAR', '0') == '1':   # patch_bblresyear: share at the banding year-end ST - j
                _jv = jnp.arange(1, Cst.shape[0] + 1)
                _fRj = trace['res_frac_grid']['value'][:, R_, C_][jnp.clip(ST[None, :] - _jv[:, None], 0, T - 1)]   # (jmax, nS, NL)
                Cst = _fRj[:, :, None, :] * _G0[None] + (1. - _fRj)[:, :, None, :] * Cst
            else:
                _fR = trace['res_frac_grid']['value'][:, R_, C_][jnp.clip(ST - 1, 0, T - 1)]           # (nS, NL)
                Cst = _fR[None, :, None, :] * _G0[None] + (1. - _fR)[None, :, None, :] * Cst
        jc = bbl['jcap'] - 1; sp_ = bbl['spos']; cl = bbl['cell'][:, None]
        return Cst[jc, sp_, 0, cl], Cst[jc, sp_, 1, cl]

    def bbl_cost(trace, rlog):   # Brownie / Seber, as refit_fields.bbl_ll (R83)
        Sa = _land_sa(trace, bbl['sel'], bbl['n_land'])
        if 'growth_s_real' in trace:   # population_model.growth_kernel: banded adults survive at the LEARNED realised rate
            Sa = trace['growth_s_real']['value']          # (time, N_land), pre-disease, at that year's simulated density
        ys, yn, cl = bbl['yidx_s'], bbl['yidx'], bbl['cell'][:, None]    # survival year (Y+1), density year (Y), cell
        S = Sa[ys, cl]
        if a.bbl_disease and 'disease_m_grid' in trace:   # patch_discoh: the forward's own m_d in the survival year
            S = S * (1. - trace['disease_m_grid']['value'][:, np.asarray(sb.rows), np.asarray(sb.cols)][ys, cl])
        elif a.bbl_disease and 'disease_mortality_amp' in trace:
            amp = trace['disease_mortality_amp']['value']
            amp = amp if amp.shape[-1] == bbl['n_land'] else jnp.reshape(amp, (len(sb.years), -1))[:, bbl['sel']]
            Nt = (trace['Na_grid']['value'] + trace['Nj_grid']['value'])[:, np.asarray(sb.rows), np.asarray(sb.cols)]
            hn_ = trace['disease_hill_n']['value']; kh = trace['disease_k_half']['value']
            hn = jnp.power(jnp.maximum(Nt, 0.) + 1e-12, hn_)
            S = S * (1. - amp[ys, cl] * (hn / (hn + kh ** hn_))[yn, cl])
        if 'survival_dd_c' in trace:   # adult_survival_dd: banded adults survive at the density-braked rate
            from src.model.density_regulation import crowding_argument
            _cs = jnp.reshape(trace['survival_dd_c']['value'], (len(sb.years), -1))
            _Kl = jnp.reshape(trace['K_flat']['value'], (len(sb.years), -1))
            if _cs.shape[1] != bbl['n_land']:
                _cs, _Kl = _cs[:, bbl['sel']], _Kl[:, bbl['sel']]
            _Nt = (trace['Na_grid']['value'] + trace['Nj_grid']['value'])[:, np.asarray(sb.rows), np.asarray(sb.cols)]
            S = S / (1. + _cs[ys, cl] * crowding_argument(_Nt[yn, cl] / jnp.maximum(_Kl[ys, cl], 1e-12)))
        _bm = trace['report_hyde_beta_bbl']['value'] if ('hyde' in bbl and 'report_hyde_beta_bbl' in trace) else None
        Hf = None
        if bbl.get('move'):
            S, Hf = _bbl_move_fields(trace, Sa, _bm)
        S = jnp.clip(S, 1e-6, 1 - 1e-6); S = jnp.where(bbl['valid'], S, 1.)
        alive = jnp.exp(jnp.cumsum(jnp.log(S), 1) - jnp.log(S)); r = jax.nn.sigmoid(rlog[bbl['ridx']])
        if Hf is not None:     # E_D[(1 - S) f] over the model's location distribution (f = human-density reporting modifier)
            P = jnp.where(bbl['valid'], alive * Hf * r, 0.)
        else:
            if _bm is not None:
                r = jnp.minimum(r * jnp.exp(_bm * bbl['hyde'][bbl['yidx'], bbl['cell'][:, None]]), .5)
            P = jnp.where(bbl['valid'], alive * (1. - S) * r, 0.)
        never = jnp.clip(1. - P.sum(1), 1e-12, 1.)
        if os.environ.get('HOUFIN_BBL_SAFELOG', '0') == '1':   # refitfix 4: no 1e-300 floor in the log -> finite Hessian
            _mp = bbl['m'] > 0
            _lP = jnp.where(_mp, bbl['m'] * jnp.log(jnp.maximum(jnp.where(_mp, P, 1.), 1e-300)), 0.)
            ll = jnp.sum(_lP) + jnp.sum((bbl['n'] - bbl['m'].sum(1)) * jnp.log(never))
        else:
            ll = jnp.sum(bbl['m'] * jnp.log(jnp.maximum(P, 1e-300))) + jnp.sum((bbl['n'] - bbl['m'].sum(1)) * jnp.log(never))
        return -a.bbl_weight * ll + .5 * jnp.sum(((rlog - np.log(.005 / .995)) / 1.5) ** 2), -ll

    lpc = None
    if a.late_prior_cell:   # R103b port: occupied = any positive real BBS row in the cell
        _yl = list(map(int, np.asarray(sb.years)))
        lpc = dict(t0=_yl.index(1993), t1=_yl.index(2010), occ=jnp.asarray(np.flatnonzero(np.isfinite(sb.first_obs))),
                   sel=jnp.asarray(np.asarray(sb.rows) * sb.Nx + np.asarray(sb.cols)), n_land=len(sb.rows))
        print(json.dumps(dict(stage='late_prior_cell', sd=a.late_prior_cell, occupied=int(lpc['occ'].size))), flush=True)

    def late_cell_cost(trace):
        out = 0.
        for k in ('Sa_flat', 'Sj_flat', 'Fmax_flat'):
            X = jnp.reshape(trace[k]['value'], (len(sb.years), -1))
            X = X if X.shape[1] == lpc['n_land'] else X[:, lpc['sel']]
            X = jnp.log(jnp.maximum(X, 1e-6)) if k == 'Fmax_flat' else (lambda c: jnp.log(c) - jnp.log1p(-c))(jnp.clip(X, 1e-6, 1 - 1e-6))
            d = X[lpc['t1']][lpc['occ']] - X[lpc['t0']][lpc['occ']]
            out = out + .5 * jnp.sum((d / a.late_prior_cell) ** 2)
        return out
    oor = None
    if a.oor:   # 11-24 patch_oor.py
        _zo = np.load(a.oor); oor = dict(t=jnp.asarray(_zo['t']), r=jnp.asarray(_zo['row']), c=jnp.asarray(_zo['col']), w=jnp.asarray(_zo['w'], float))
        print(json.dumps(dict(stage='oor', cell_years=int(_zo['t'].size), weight=a.oor_weight, power=a.oor_power, file=a.oor)), flush=True)
    absn = None
    if a.range_absence:   # rangev2-style ABSENCE constraints on cell totals (zero cost k log(1 + N/k), N on the route-count scale)
        za = np.load(a.range_absence)
        absn = dict(t=jnp.asarray(za['t']), r=jnp.asarray(za['row']), c=jnp.asarray(za['col']), w=jnp.asarray(za['w']),
                    scale=float(sb.data['pop_scalar']), n=int(za['t'].size))
        print(json.dumps(dict(stage='range_absence', n_cell_years=absn['n'])), flush=True)
    rprs = None
    if a.range_presence:  # native-range PRESENCE constraints on cell totals (same NB2 detection model as the absences)
        zp = np.load(a.range_presence)
        rprs = dict(t=jnp.asarray(zp['t']), r=jnp.asarray(zp['row']), c=jnp.asarray(zp['col']), w=jnp.asarray(zp['w']),
                    scale=float(sb.data['pop_scalar']), n=int(zp['t'].size))
        print(json.dumps(dict(stage='range_presence', n_cell_years=rprs['n'], total_weight=float(np.sum(zp['w'])))), flush=True)
    nat = None
    spc = None
    if a.specimens:   # P(y_cd > 0) = 1 - exp(-s_era E^beta g(N_cd)); nuisances [log s pre-1910, log s 1910-40, logit beta]
        import specimen_lik as SL
        _z = np.load(a.specimens)
        spc = {k: jnp.asarray(_z[k]) for k in ('w', 'cell', 'E', 'pos', 'tmask', 'era', 'y')}
        spc.update(rows=jnp.asarray(np.asarray(sb.data['land_rows'])), cols=jnp.asarray(np.asarray(sb.data['land_cols'])),
                   scale=float(sb.data['pop_scalar']), SL=SL)
        print(json.dumps(dict(stage='specimens', rows=int(_z['w'].size), positive=int(_z['pos'].sum()),
                              weighted_absences=float(((1 - _z['pos']) * _z['w']).sum()), source=str(a.specimens))), flush=True)
    if a.drop_pseudozeros:   # the pseudo-zero evidence must MOVE, not vanish (2026-11-09 absence-gap bug)
        _pzm = np.asarray(sb.data['obs_obsroute_idx']) < 0
        _yrs_i = np.asarray(sb.data['obs_time_indices'])[_pzm]
        _lutc = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(np.asarray(sb.rows), np.asarray(sb.cols)))}
        _pzk = {(int(t), _lutc[(int(r), int(c))]) for t, r, c in zip(_yrs_i, np.asarray(sb.data['obs_rows'])[_pzm],
                                                                       np.asarray(sb.data['obs_cols'])[_pzm]) if (int(r), int(c)) in _lutc}
        _absk = set() if absn is None else {(int(t), _lutc[(int(r), int(c))]) for t, r, c in zip(np.asarray(za['t']), za['row'], za['col'])}
        _spk = set()
        if a.specimens:   # cell-years the specimen term scores: tmask[i, t] > 0 for rows with w > 0
            _zs = np.load(a.specimens)
            _spk = {(int(t), int(_zs['cell'][i])) for i in np.flatnonzero(_zs['w'] > 0) for t in np.flatnonzero(_zs['tmask'][i] > 0)}
        _ook = set() if oor is None else {(int(t), _lutc[(int(r), int(c))]) for t, r, c in zip(_zo['t'], _zo['row'], _zo['col']) if (int(r), int(c)) in _lutc}   # 11-24: the OOR loss replaces them there
        _miss = _pzk - _absk - _spk - _ook
        assert not _miss, f'--drop_pseudozeros: {len(_miss)} pseudo-zero cell-years are in neither --range_absence, the specimen term nor --oor'
        print(json.dumps(dict(stage='pz_coverage', pz=len(_pzk), in_absence=len(_pzk & _absk), specimen_only=len((_pzk - _absk) & _spk),
                              oor_only=len((_pzk - _absk - _spk) & _ook))), flush=True)
    if a.natal:   # banding-movement likelihood (2026-11-07 night; module natal_lik.py by the lever-probe subagent, validated)
        import natal_lik as NLK
        _nr = np.load(a.natal)
        _keys = ('land_rows', 'land_cols', 'juvenile_fft_kernel_stack', 'juvenile_edge_correction_stack',
                 'adult_fft_kernel', 'adult_edge_correction', 'initpop_latent')
        _keys = _keys + tuple(k for k in ('regk_mW', 'adult_fft_kernel_E', 'adult_edge_correction_E') if k in sb.data)
        _dnp = {k: np.asarray(sb.data[k]) for k in _keys}
        if 'regk_n_west' in sb.data:
            _dnp['regk_n_west'] = int(sb.data['regk_n_west'])
        nat = dict(cache=NLK.build_cache(_dnp, np.asarray(sb.years), sb.latd, sb.lon, juv=_nr['juv'], adult=_nr['adult'], dtype=np.float64,
                                         adult_journey=bool(getattr(ap, 'ADULT_JOURNEY', False))),
                   T=len(sb.years), sel=jnp.asarray(np.asarray(sb.rows) * sb.Nx + np.asarray(sb.cols)), NLK=NLK)
        print(json.dumps(dict(stage='natal', juv=int(_nr['juv'].shape[0]), adult=int(_nr['adult'].shape[0]),
                              form=a.natal_form, t_offset=a.natal_t_offset, weight=a.natal_weight)), flush=True)
        _RHn = dict(ap._POP_SPEC.get("report_hyde") or {})
        if _RHn.get('enabled'):   # code_mv: destination reporting modifier exp(beta_n (h - h_med)), h at the recovery year
            _hn = np.asarray(np.load(_RHn['file'])['h'], np.float64)
            nat['cache']['hyde'] = jnp.asarray(_hn - float(np.median(_hn)))
            print(json.dumps(dict(stage='natal_report_hyde', h_median=float(np.median(_hn)))), flush=True)
        _LEc = dict(dict(ap._POP_SPEC.get('encounter_type') or {}).get('live_effort') or {})   # patch_leff1127
        if _LEc.get('enabled'):
            _ez = np.load(_LEc['file']); _e = np.asarray(_ez['e'], np.float64)
            if _e.shape[0] != len(sb.years) or int(_ez['years'][0]) != int(np.asarray(sb.years)[0]):
                raise ValueError(f'live_effort file years {_ez["years"][0]}..{_ez["years"][-1]} != model years')
            nat['cache']['effort'] = jnp.asarray(_e)
            print(json.dumps(dict(stage='natal_live_effort', file=_LEc['file'], cell_years_nonzero=int((_e > 0).sum()))), flush=True)
        # code_mv 2026-11-15 hydepub: population_model.report_hyde.natal_public_only (default false = the term as before): the
        # banding-records human-population multiplier applies to public reports only; live recaptures get none
        nat['hyde_pub'] = bool(_RHn.get('natal_public_only', False))
        if nat['hyde_pub']:
            if nat['cache']['juv']['live'] is None:
                raise ValueError("report_hyde.natal_public_only needs a records file with the encounter-type column (col 5)")
            print(json.dumps(dict(stage='natal_report_hyde_public_only', hyde_in_cache=('hyde' in nat['cache']),
                                  juv_live=int(np.asarray(nat['cache']['juv']['live']).sum()),
                                  adult_live=(0 if nat['cache']['adult'] is None else int(np.asarray(nat['cache']['adult']['live']).sum())))), flush=True)
        # code_mv 2026-11-15: population_model.natal.intermediate_moves (default false = the term as before): records with a
        # multi-year gap also take the forward's adult step in each unobserved year (natal_lik._imv_setup)
        nat['imv'] = bool(dict(ap._POP_SPEC.get("natal") or {}).get("intermediate_moves", False))
        if nat['imv']:
            print(json.dumps(dict(stage='natal_intermediate_moves', juv_multi_year=int(nat['cache']['juv']['imv_idx'].size),
                                  adult_multi_year=(0 if nat['cache']['adult'] is None else int(nat['cache']['adult']['imv_idx'].size)))), flush=True)
    nviab = None
    if a.native_viable:
        _nv = np.load(a.native_viable)
        nviab = dict(regions={k: jnp.asarray(np.asarray(_nv[k]).astype(int)) for k in _nv.files},
                     sel=jnp.asarray(np.asarray(sb.rows) * sb.Nx + np.asarray(sb.cols)), n_land=len(sb.rows))
        print(json.dumps(dict(stage='native_viable', scale=a.native_viable_scale, cells={k: int(v.size) for k, v in nviab['regions'].items()})), flush=True)

    def native_viable_cost(trace):
        def L(k):
            X = jnp.reshape(trace[k]['value'], (len(sb.years), -1))
            return X if X.shape[1] == nviab['n_land'] else X[:, nviab['sel']]
        lam0 = L('Sa_flat')[0] + L('Sj_flat')[0] * L('Fmax_flat')[0]
        c = 0.
        for cells in nviab['regions'].values():
            mlog = jnp.mean(jnp.log(jnp.maximum(lam0[cells], 1e-6)))
            c = c + .5 * (jnp.minimum(mlog, 0.) / a.native_viable_scale) ** 2
        return c

    trough = None
    if a.trough_pin and not a.trough:   # F3 (code_diag): the pin reuses the --trough machinery with a zero hinge weight
        a.trough = '0,0'
    if a.trough:   # DIAGNOSTIC (user-approved 2026-11-07): Great Plains as the early trough -- soft hinge on the 1902-1950 mean
        _tz = np.load(a.trough_cells); _w, _mg = map(float, a.trough.split(','))   # potential lambda, GP below E Temp. Forests
        _yl = np.asarray(sb.years).astype(int)
        trough = dict(t=jnp.asarray(np.flatnonzero((_yl >= 1902) & (_yl <= 1950))), gp=jnp.asarray(_tz['gp']), etf=jnp.asarray(_tz['etf']),
                      w=_w, margin=_mg, sel=jnp.asarray(np.asarray(sb.rows) * sb.Nx + np.asarray(sb.cols)), n_land=len(sb.rows))
        print(json.dumps(dict(stage='trough', weight=_w, margin=_mg, gp_cells=int(_tz['gp'].size), etf_cells=int(_tz['etf'].size))), flush=True)
        trough['pin_w'], trough['pin_d0'] = (map(float, a.trough_pin.split(',')) if a.trough_pin else (0., 0.))
        if a.trough_pin:
            print(json.dumps(dict(stage='trough_pin', weight=trough['pin_w'], D0=trough['pin_d0'])), flush=True)

    def trough_cost(trace):
        def L(k):
            X = jnp.reshape(trace[k]['value'], (len(sb.years), -1))
            return X if X.shape[1] == trough['n_land'] else X[:, trough['sel']]
        lam = (L('Sa_flat') + L('Sj_flat') * L('Fmax_flat'))[trough['t']]
        D = jnp.mean(lam[:, trough['gp']].mean(1) - lam[:, trough['etf']].mean(1))
        _c = 0.5 * trough['w'] * jnp.maximum(D + trough['margin'], 0.) ** 2
        if trough['pin_w']:   # F3 two-sided pin (code_diag)
            _c = _c + 0.5 * trough['pin_w'] * (D - trough['pin_d0']) ** 2
        return _c, D

    lsig_prior = lambda sg: -0.5 * (sg / sig_scale) ** 2       # HalfNormal log density up to a constant

    def row_ll(u, mu0, phib, kap):    # NB2 log pmf at mean mu0 e^u, concentration phib * max(mu,1e-3)^kappa (the model's own)
        mu = mu0 * jnp.exp(u)
        ph = phib * (jnp.power(ap.smooth_mu_floor(mu0 if _CONC_MU0 else mu), kap) if kappa_on else 1.)   # 11-23 HOUFIN_CONC_AT_MU0: concave inner
        return (gammaln(y + ph) - gammaln(ph) - gammaln(y + 1.) + ph * (jnp.log(ph) - jnp.log(ph + mu))
                + y * (jnp.log(jnp.maximum(mu, 1e-300)) - jnp.log(ph + mu)))

    def route_prior(alpha):
        """-log p(e) and its first two derivatives for the route-effect prior. alpha None: standard normal (as before).
        alpha given (--route_skew): CENTRED skew-normal with mean 0, variance 1 and shape alpha (alpha = 0 -> normal), so
        sigma keeps its meaning as the route-effect SD and the route mean stays 0. Includes the normalising constant, so the
        Laplace NLL is -f + sum P(e*) + .5 sum log(H_data + P''(e*)) - .5 n log(2 pi) for either prior."""
        if alpha is None:
            P = lambda e: 0.5 * e ** 2 + 0.5 * jnp.log(2. * jnp.pi)
        else:
            dl = alpha / jnp.sqrt(1. + alpha ** 2); om = 1. / jnp.sqrt(1. - 2. * dl ** 2 / jnp.pi); xi = -om * dl * jnp.sqrt(2. / jnp.pi)
            P = lambda e: (-jnp.log(2.) + jnp.log(om) + 0.5 * jnp.log(2. * jnp.pi) + 0.5 * ((e - xi) / om) ** 2
                           - jax.scipy.special.log_ndtr(alpha * (e - xi) / om))
        P1 = jax.vmap(jax.grad(P)); P2 = jax.vmap(jax.grad(jax.grad(P)))
        return P, P1, P2

    def laplace(mu0, phib, kap, sg, m=0., e_init=None, alpha=None):
        """Laplace-marginal observation NLL over training rows; returns (nll, e*, H)."""
        f = lambda u: jnp.sum(w * row_ll(u, mu0, phib, kap))
        d1 = jax.grad(f)
        d2 = lambda u: jax.jvp(d1, (u,), (jnp.ones_like(u),))[1]        # rows are independent: Hessian is diagonal
        seg = lambda v: jax.ops.segment_sum(jnp.where(on, v, 0.), idc, num_segments=n_route)
        P, P1, P2 = route_prior(alpha)

        def step(e, _):
            u = jnp.where(on, m + sg * e[idc], 0.)
            g = sg * seg(d1(u)) - P1(e)
            H = sg ** 2 * jnp.maximum(-seg(d2(u)), 0.) + P2(e)
            return e + jnp.clip(g / H, -1., 1.), None      # damped: a cold start can see |g| ~ 1e3
        e, _ = jax.lax.scan(step, jnp.zeros(n_route) if e_init is None else e_init, None, length=a.newton)
        u = jnp.where(on, m + sg * e[idc], 0.)
        H = sg ** 2 * jnp.maximum(-seg(d2(u)), 0.)
        if alpha is None:   # unchanged expression (bitwise-identical to earlier fits)
            nll = -f(u) + 0.5 * jnp.sum(e ** 2) + 0.5 * jnp.sum(jnp.log1p(H))
        else:   # routes without training rows integrate to exactly 0 (prior only): sum over routes WITH data
            has = seg(jnp.ones_like(u)) > 0
            nll = -f(u) + jnp.sum(jnp.where(has, P(e) + 0.5 * jnp.log(H + P2(e)) - 0.5 * jnp.log(2. * jnp.pi), 0.))
        return nll, e, H, -f(u), jnp.sum(~jnp.isfinite(row_ll(u, mu0, phib, kap)) & trn), jnp.max(jnp.abs(e))

    _AP = {'p': None}   # code_mv: current adult banding constants (set after natal_init; refreshed between rounds)
    def parts(x, e_init=None, arr=None, apc=None):
        x, rsk = (x[:-1], x[-1]) if a.route_skew else (x, None)
        _nsp = 4 if a.specimen_counts else 3
        x, xsp = (x[:-_nsp], x[-_nsp:]) if spc is not None else (x, None)
        x, xn = (x[:-2], x[-2:]) if nat is not None else (x, None)
        x, xw = (x[:-ywg['n']], x[-ywg['n']:]) if ywg is not None else (x, None)
        x, cc3 = (x[:-ccnt['npar']], x[-ccnt['npar']:]) if ccnt is not None else (x, None)
        x, rl = (x[:-12], x[-12:]) if bbl is not None else (x, None)
        x, cb = (x[:-3], x[-3:]) if crate is not None else (x, None)
        x, m = (x[:-1], x[-1]) if a.route_mean else (x, 0.)
        xs, lsg = (x, jnp.log(sigma0)) if a.fix_sigma else (x[:-1], x[-1])
        sg = jnp.exp(lsg)
        lp, trace = log_density(array_model, (), {'arrays': arrays if arr is None else arr}, coords.constrain(xs))
        so = trace['obs']; v = so['fn'].log_prob(so['value'])
        v = v * (so['scale'] if so.get('scale') is not None else 1.)
        if so.get('mask') is not None:
            v = jnp.where(so['mask'], v, 0.)
        obs_model = jnp.sum(v)                                    # the model's obs term at route effect 0 (removed)
        mu0 = jnp.where(trn, trace['expected_obs']['value'], 1.)  # includes the first-year offset; route effect 0
        wcost = 0.
        if ywg is not None:
            _E, wcost = wiggle(xw)
            mu0 = mu0 * jnp.exp(jnp.where(ywg['act'], _E[ywg['reg'], ywg['yi']], 0.))
        kap = trace['obs_conc_kappa']['value'] if kappa_on else 0.
        phib = jnp.where(trn, trace['obs_concentration']['value'], 1.) / (jnp.power(ap.smooth_mu_floor(mu0), kap) if kappa_on else 1.)
        nll_r, e, H, cond, nbad, emax = laplace(mu0, phib, kap, sg, m, e_init, alpha=rsk)
        if rsk is not None:   # weak prior on the skew-normal shape: alpha ~ N(0, 5^2)
            nll_r = nll_r + 0.5 * (rsk / 5.) ** 2
        sn = trace['nest_loglik']; nest = jnp.sum(sn['fn'].log_prob(sn['value']) * (sn['scale'] if sn.get('scale') is not None else 1.))
        prior_sig = 0. if a.fix_sigma else lsig_prior(sg)
        # PRES_K_BBS (A7, 12-08; switch HOUFIN_PRES_K_BBS=1): presence size = the fitted BBS NB2 size at the same mean,
        # phi(N) = concentration x smooth_mu_floor(N)^kappa (eq. 17 / S34, tier 0); off = the constant presence_k
        _pkb = os.environ.get('HOUFIN_PRES_K_BBS', '0') == '1'
        if _pkb:
            _c0 = trace['concentration']['value']; _kp = trace['obs_conc_kappa']['value'] if kappa_on else 0.
            kfun = (lambda N_: _c0 * jnp.power(ap.smooth_mu_floor(jnp.maximum(N_, 0.)), _kp)) if kappa_on else (lambda N_: _c0 * jnp.ones_like(N_))
        else:
            kfun = None
        pcost = 0.
        if pres is not None:
            Nl = (trace['Na_grid']['value'] + trace['Nj_grid']['value'])[:, pres['rows'], pres['cols']] * pres['scale']
            A = jnp.sum(Nl[pres['t'][:, None], pres['src']] * pres['w'], axis=1)
            kk = kfun(A) if _pkb else a.presence_k
            pcost = jnp.sum(-jnp.log(jnp.maximum(-jnp.expm1(-kk * jnp.log1p(A / kk)), 1e-300)))
        ecost = 0.
        if estab is not None:
            Ng = trace['Na_grid']['value'] + trace['Nj_grid']['value']
            g = trace['allee_gamma']['value']; kk_ = ap.ALLEE_AGG_K

            def mated(x):
                return -jnp.expm1(-x) if kk_ is None else -jnp.expm1(-kk_ * jnp.log1p(x / kk_))

            def E(tidx):   # P(state established at year index tidx): OR over the state's cells of sigmoid((mated - theta)/tau)
                mf = mated(g * Ng[tidx[:, None], estab['rows'], estab['cols']])
                e = jax.nn.sigmoid((mf - a.estab_theta) / a.estab_tau) * estab['mask']
                return 1. - jnp.exp(jnp.sum(jnp.log1p(-jnp.clip(e, 0., 1. - 1e-12)), axis=1))
            e_lo = E(jnp.maximum(estab['t_lo'], 0)); e_hi = E(estab['t_hi'])
            ecost = -jnp.sum(estab['has_lo'] * jnp.log(jnp.clip(1. - e_lo, 1e-9, 1.))) - jnp.sum(jnp.log(jnp.clip(e_hi, 1e-9, 1.)))
        acost = 0.
        if absn is not None:
            # 2026-11-10 (audit A3-1): the absence is the NB2 zero of a BBS-like route count (pzfull replaces the pseudo-zero
            # BBS rows), so its mean is the BBS mean: s x the breeders A_t (Na_grid), not the post-breeding total.
            Na = trace['Na_grid']['value'][absn['t'], absn['r'], absn['c']] * absn['scale']
            _ka = kfun(Na) if _pkb else a.presence_k
            acost = jnp.sum(absn['w'] * _ka * jnp.log1p(jnp.maximum(Na, 0.) / _ka))
        ocost = 0.
        if oor is not None and os.environ.get('HOUFIN_OOR_HINGE', '0') == '1':
            # refitfix 3: breeders only, one n50 hinge, constant cost per n50 of breeders above it (colonies, not leakage)
            _Bo = jnp.maximum(trace['Na_grid']['value'][oor['t'], oor['r'], oor['c']], 0.)
            _zo = _Bo * trace['allee_gamma']['value'] / jnp.log(2.) - 1.
            _tau_o = float(os.environ.get('HOUFIN_OOR_TAU', '0.05'))
            ocost = a.oor_weight * jnp.sum(oor['w'] * _tau_o * jax.nn.softplus(_zo / _tau_o))
        elif oor is not None:
            _No = (trace['Na_grid']['value'] + trace['Nj_grid']['value'])[oor['t'], oor['r'], oor['c']]
            _uo = jnp.maximum(_No, 0.) * trace['allee_gamma']['value'] / jnp.log(2.)
            ocost = a.oor_weight * jnp.sum(oor['w'] * jnp.log1p(_uo ** a.oor_power)) / a.oor_power
        rpcost = 0.
        if rprs is not None:
            Np = (trace['Na_grid']['value'] + trace['Nj_grid']['value'])[rprs['t'], rprs['r'], rprs['c']] * rprs['scale']
            kk = kfun(jnp.maximum(Np, 0.)) if _pkb else (a.range_presence_k or a.presence_k)
            _pdet = -jnp.expm1(-kk * jnp.log1p(jnp.maximum(Np, 0.) / kk))
            if a.range_presence_persist is not None:   # back-cast honesty: occupied in year t only with probability pi
                _pdet = a.range_presence_persist * _pdet + (1. - a.range_presence_persist)
            rpcost = jnp.sum(rprs['w'] * -jnp.log(jnp.maximum(_pdet, 1e-300)))
        ccost, cnll = (0., 0.) if cb is None else cbc_rate_cost(trace, cb)
        ccost = a.cbc_weight * ccost
        cc_nll = 0.
        if ccnt is not None:
            _cc, cc_nll = cbc_count_cost(trace, cc3); ccost = ccost + _cc
        if lpc is not None:
            ccost = ccost + late_cell_cost(trace)
        dcost, dlr = 0., jnp.zeros(5)
        if dd is not None:
            dcost, dlr = depression_cost(); ccost = ccost + dcost
        if a.nest_weight != 1.0:
            ccost = ccost - (a.nest_weight - 1.0) * (trace['nest_loglik_exposure']['value'] + trace['nest_loglik_count']['value'])
        bnll = 0.
        if bbl is not None:
            _bc, bnll = bbl_cost(trace, rl); ccost = ccost + _bc
        if saa is not None:
            _sa = _land_sa(trace, saa['sel'], saa['n_land'])[saa['t']][:, saa['c']].mean()
            ccost = ccost + .5 * ((_sa - saa['mu']) / saa['sd']) ** 2
        tcost, tD = (0., 0.) if trough is None else trough_cost(trace)
        ncost, njuv, nad = 0., 0., 0.
        if nat is not None:
            gm = jax.nn.softplus(xn[0]) if a.natal_gamma_fixed is None else jnp.asarray(float(a.natal_gamma_fixed)); ga = xn[1]
            _enc = bool(getattr(ap, 'ENCOUNTER_TYPE', False))   # code_mv encounter_type: the records-only adult stay factor
            _nn, _np = nat['NLK'].natal_nll(trace, nat['cache'], nat['T'], nat['sel'], gamma=gm,   # is removed (xn[1] unused)
                                             adult_stay_logit=(None if _enc else ga),
                                             form=a.natal_form, t_offset=a.natal_t_offset, share=None, return_parts=True,
                                             adult_fixed_p=(nat.get('adult_pa') if apc is None else apc),
                                             intermediate_moves=nat.get('imv', False), hyde_public_only=nat.get('hyde_pub', False))
            ncost = a.natal_weight * _nn + .5 * gm ** 2 + (0. if _enc else .5 * (ga / 2.) ** 2)
            njuv, nad = _np['juv_ll'], _np['adult_ll']
        scost, snll = 0., 0.
        if spc is not None:
            _Ns = (trace['Na_grid']['value'] + trace['Nj_grid']['value'])[:, spc['rows'], spc['cols']] * spc['scale']
            _bt = jax.nn.sigmoid(xsp[2])
            if a.specimen_counts:
                snll = spc['SL'].specimen_nll_counts(_Ns, spc, xsp[:2], _bt, xsp[3], **({'k': kfun} if _pkb else {}))
                scost = snll + .5 * (xsp[3] / 2.) ** 2
            else:
                snll = spc['SL'].specimen_nll(_Ns, spc, xsp[:2], _bt, **({'k': kfun} if _pkb else {}))
                scost = snll
            scost = scost + .5 * jnp.sum((xsp[:2] / 3.) ** 2) - (jnp.log(_bt) + jnp.log1p(-_bt))   # log s ~ N(0,3); beta ~ Beta(2,2) (MAP: no Jacobian)
            if a.hmc or a.is_draws > 0 or a.curv_profile > 0:   # HMC / IS sample the logit; Jacobians cover the model coordinates only, so add this block's
                scost = scost - (jnp.log(_bt) + jnp.log1p(-_bt))   # logit Jacobian beta(1-beta) here (verifier 2026-11-08: target was Uniform(0,1) on beta)
        nvcost = 0. if nviab is None else native_viable_cost(trace)
        obj = -(lp - obs_model) + a.bbs_weight * nll_r - prior_sig + 0.5 * m ** 2 + pcost + acost + rpcost + ecost + ccost + wcost + tcost + ncost + scost + nvcost + ocost
        return obj, dict(oor_cost=jnp.asarray(ocost, float), trough_cost=jnp.asarray(tcost, float), trough_D=jnp.asarray(tD, float), specimen_nll=jnp.asarray(snll, float),
                         native_viable_cost=jnp.asarray(nvcost, float),
                         route_skew=jnp.asarray(0. if rsk is None else rsk, float),
                         natal_cost=jnp.asarray(ncost, float), natal_juv_ll=jnp.asarray(njuv, float), natal_adult_ll=jnp.asarray(nad, float),cbc_rate_nll=jnp.asarray(cnll, float), cbc_count_nll=jnp.asarray(cc_nll, float), cbc_circle_sd=jnp.asarray(1. if cc3 is None else jnp.exp(cc3[-1]), float), bbl_nll=jnp.asarray(bnll, float), depression_cost=jnp.asarray(dcost, float),
                         depression_y1=jnp.exp(dlr[0]), depression_y3=jnp.exp(dlr[2]), depression_y5=jnp.exp(dlr[4]),
                         cbc_s=jnp.asarray(0. if cb is None else cb[0], float), cbc_p=jnp.asarray(0. if cb is None else cb[1], float),
                         cbc_logphi=jnp.asarray(0. if cb is None else cb[2], float),
marginal_obs=nll_r, conditional_obs=cond, nest=-nest, nonfinite_rows=nbad, e_absmax=emax, obs_model_eps0=-obs_model, sigma=sg, route_mean=jnp.asarray(m, float), presence_cost=jnp.asarray(pcost, float), absence_cost=jnp.asarray(acost, float), range_presence_cost=jnp.asarray(rpcost, float), establishment_cost=jnp.asarray(ecost, float)), e

    if a.arrays_as_args:   # code_diag: data arrays as jit arguments (no constant capture); default = the original closure
        _vg_a = jax.jit(jax.value_and_grad(lambda x, e0, arr, apc: parts(x, e0, arr, apc=apc)[0]))
        _info_a = jax.jit(lambda x, e0, arr, apc: parts(x, e0, arr, apc=apc)[1:])
        _vg = lambda x, e0: _vg_a(x, e0, arrays, _AP['p'])
        _info = lambda x, e0: _info_a(x, e0, arrays, _AP['p'])
    elif a.arg_min_mb >= 0:
        # code_mv 2026-11-13 (litfix): LARGE data arrays (Z, Z_disp, learned-kernel Z_disp nodes, ...) enter as jit ARGUMENTS; the
        # small ones stay closed over exactly as before (some, e.g. lk_Zd_logb, are read concretely by the model). The full closure
        # embedded 5.47 GB of constants in the learned-kernel compile -> RESOURCE_EXHAUSTED "Failed to allocate buffer for Literal".
        _bigk = sorted(k for k, v in arrays.items() if v.nbytes >= a.arg_min_mb * 2 ** 20)
        _small = {k: v for k, v in arrays.items() if k not in _bigk}
        _bigd = {k: arrays[k] for k in _bigk}
        print(json.dumps(dict(stage='arrays_as_args', keys=_bigk, gb=round(sum(arrays[k].nbytes for k in _bigk) / 1e9, 3),
                              closed_over_mb=round(sum(v.nbytes for v in _small.values()) / 2 ** 20, 1))), flush=True)
        _vg_b = jax.jit(jax.value_and_grad(lambda x, e0, big, apc: parts(x, e0, {**_small, **big}, apc=apc)[0]))
        _info_b = jax.jit(lambda x, e0, big, apc: parts(x, e0, {**_small, **big}, apc=apc)[1:])
        _vg = lambda x, e0: _vg_b(x, e0, _bigd, _AP['p'])
        _info = lambda x, e0: _info_b(x, e0, _bigd, _AP['p'])
    else:
        # code_mv 2026-11-13: the adult banding constants enter as a jit ARGUMENT (_AP['p']) so they can be refreshed from the
        # current state between L-BFGS rounds without recompiling (refresh loop at the minimize call)
        _vg0 = jax.jit(jax.value_and_grad(lambda x, e0, apc: parts(x, e0, apc=apc)[0]))
        _info0 = jax.jit(lambda x, e0, apc: parts(x, e0, apc=apc)[1:])
        _vg = lambda x, e0: _vg0(x, e0, _AP['p'])
        _info = lambda x, e0: _info0(x, e0, _AP['p'])
    _E = {'e': jnp.zeros(n_route)}          # inner-solve start; stays 0 unless --laplace_warm
    if a.laplace_warm and _eps_saved is not None and _eps_saved.size == n_route:   # start from the init's own route effects
        _E['e'] = jnp.asarray((_eps_saved * sig_cfg - _m_saved) / sigma0)
        print(json.dumps(dict(stage='laplace_warm_init', e_absmax=float(np.max(np.abs(np.asarray(_E['e'])))))), flush=True)
    vg = lambda x: _vg(x, _E['e'])
    info = lambda x: _info(x, _E['e'])

    def _resume(key, n):   # a saved nuisance block from --init, if present with the right size
        try:
            with np.load(a.init) as _z:
                return np.asarray(_z[key], np.float64).ravel() if (key in _z.files and _z[key].size == n) else None
        except Exception:
            return None
    x0 = np.asarray(coords.x0, np.float64)
    if not a.fix_sigma:
        x0 = np.append(x0, np.log(sigma0))
    if a.route_mean:
        x0 = np.append(x0, 0.)
    if crate is not None:   # s initialised at log(sum y / sum A) at the init state; p .6; log phi 0
        _xx = x0[:-1] if a.route_mean else x0
        _xs = _xx if a.fix_sigma else _xx[:-1]
        _, _tr = log_density(array_model, (), {'arrays': arrays}, coords.constrain(jnp.asarray(_xs)))
        _Nl = (np.asarray(_tr['Na_grid']['value']) + np.asarray(_tr['Nj_grid']['value']))[:, np.asarray(crate['rows']), np.asarray(crate['cols'])] * crate['scale']
        _A = (_Nl[np.asarray(crate['t'])[:, None], np.asarray(crate['src'])[np.asarray(crate['c'])]] * np.asarray(crate['w'])[np.asarray(crate['c'])]).sum(1)
        s0 = float(np.log(max(float(np.asarray(crate['y']).sum()), 1.) / max(float(_A.sum()), 1e-12)))
        x0 = np.append(x0, [s0, .6, 0.])
        print(json.dumps(dict(stage='cbc_rate_init', s0=s0, A_sum=float(_A.sum()))), flush=True)
    if bbl is not None:   # resumes the saved BBL reporting parameters when the init carries them (2026-11-07 fix)
        _rb = _resume('laplace_bbl', 12)
        x0 = np.append(x0, _rb if _rb is not None else np.full(12, np.log(.005 / .995)))
        print(json.dumps(dict(stage='bbl_init', resumed=_rb is not None)), flush=True)
    if ccnt is not None:   # s at log(sum y / sum A e^{.6 le}) at the init state; p .6; log phi 0
        _xx = x0[:-12] if bbl is not None else x0
        _xx = _xx[:-3] if crate is not None else _xx
        _xx = _xx[:-1] if a.route_mean else _xx
        _xs = _xx if a.fix_sigma else _xx[:-1]
        _, _tr = log_density(array_model, (), {'arrays': arrays}, coords.constrain(jnp.asarray(_xs)))
        _Nl = (np.asarray(_tr['Na_grid']['value']) + np.asarray(_tr['Nj_grid']['value']))[:, np.asarray(ccnt['rows']), np.asarray(ccnt['cols'])] * ccnt['scale']
        _A = (_Nl[np.asarray(ccnt['t'])[:, None], np.asarray(ccnt['src'])] * np.asarray(ccnt['w'])).sum(1) * np.exp(.6 * np.asarray(ccnt['le']))
        s0 = float(np.log(max(float(np.asarray(ccnt['y']).sum()), 1.) / max(float(_A.sum()), 1e-12)))
        _rc = _resume('laplace_cbc_counts', ccnt['npar'])   # resume the saved CBC count parameters (2026-11-07 fix)
        if _rc is None:                                     # init without the log-tau slot (pre 2026-11-10): start tau at 1
            _rc = _resume('laplace_cbc_counts', ccnt['npar'] - 1); _rc = None if _rc is None else np.append(_rc, 0.)
        if _rc is None and ccnt['has_gam']:                 # 3-parameter init + new drift slot: resume and start gam at 0
            _rc = _resume('laplace_cbc_counts', 3); _rc = None if _rc is None else np.append(_rc, [0., 0.])
        x0 = np.append(x0, _rc if _rc is not None else [s0, .6, 0.] + ([0.] if ccnt['has_gam'] else []) + [0.])
        print(json.dumps(dict(stage='cbc_counts_init', s0=s0, resumed=_rc is not None)), flush=True)
    if ywg is not None:   # z = 0, s = the half-normal scale; resumes from a saved wiggle if the init carries one
        _xw = np.append(np.zeros(3 * ywg['nY']), np.log(a.year_wiggle))
        try:
            with np.load(a.init) as _zi:
                if 'laplace_year_wiggle_x' in _zi.files and _zi['laplace_year_wiggle_x'].size == ywg['n']:
                    _xw = np.asarray(_zi['laplace_year_wiggle_x'], np.float64)
        except Exception:
            pass
        x0 = np.append(x0, _xw)
    if nat is not None:   # [gamma_raw, g_adult]; gamma = softplus(gamma_raw) init .3; resumes a saved block
        _rn = _resume('laplace_natal', 2)
        x0 = np.append(x0, _rn if _rn is not None else [float(np.log(np.expm1(.3))), 0.])
        _nc = int(np.asarray(coords.x0).size)
        _, _trn = log_density(array_model, (), {'arrays': arrays}, coords.constrain(jnp.asarray(x0[:_nc])))
        nat['adult_pa'] = jnp.asarray(nat['NLK'].adult_departure_constants(_trn, nat['cache'], nat['T'], nat['sel'], t_offset=a.natal_t_offset))
        if os.environ.get('HOUFIN_NATAL_APC_SAVE'):   # patch_apc 12-11
            np.savez(os.environ['HOUFIN_NATAL_APC_SAVE'], adult_pa=np.asarray(nat['adult_pa'], np.float64), init=str(a.init))
        if os.environ.get('HOUFIN_NATAL_APC_LOAD'):   # patch_apc 12-11
            _apl = np.asarray(np.load(os.environ['HOUFIN_NATAL_APC_LOAD'])['adult_pa'], np.float64)
            if _apl.shape != tuple(np.shape(nat['adult_pa'])):
                raise SystemExit(f'REFUSE: HOUFIN_NATAL_APC_LOAD shape {_apl.shape} != {np.shape(nat["adult_pa"])}')
            print(json.dumps(dict(stage='natal_apc_load', file=os.environ['HOUFIN_NATAL_APC_LOAD'], computed_mean=float(np.mean(np.asarray(nat['adult_pa']))), loaded_mean=float(_apl.mean()))), flush=True)
            nat['adult_pa'] = jnp.asarray(_apl)
        print(json.dumps(dict(stage='natal_init', resumed=_rn is not None, adult_p_fixed_mean=float(np.mean(np.asarray(nat['adult_pa'])))), ), flush=True)
        _AP['p'] = nat['adult_pa']
    if spc is not None:   # [log s0, log s1, logit beta] at the agent's profiled values (s ~ .02, beta ~ .75); resumes a saved block
        if a.specimen_counts:
            _rs = _resume('laplace_specimens', 4)
            if _rs is None:
                _r3 = _resume('laplace_specimens', 3); _rs = np.append(_r3 if _r3 is not None else [-3.9, -3.8, 1.1], 0.)
        else:
            _rs = _resume('laplace_specimens', 3)
            if _rs is None:
                _r4 = _resume('laplace_specimens', 4); _rs = _r4[:3] if _r4 is not None else None
        x0 = np.append(x0, _rs if _rs is not None else [-3.9, -3.8, 1.1])
        print(json.dumps(dict(stage='specimens_init', resumed=_rs is not None)), flush=True)
    if a.route_skew:   # skew-normal shape alpha (0 = normal); resumes a saved value
        _rk = _resume('laplace_route_skew', 1)
        x0 = np.append(x0, _rk if _rk is not None else [0.])
        print(json.dumps(dict(stage='route_skew_init', resumed=_rk is not None)), flush=True)
    if getattr(ap, '_MANIFOLD_FORM', '') == 'field_corr':   # code_mv 11-13: field-scale correlations + prior cost at x0
        _, _trf = log_density(array_model, (), {'arrays': arrays}, coords.constrain(jnp.asarray(np.asarray(x0)[:int(np.asarray(coords.x0).size)])))
        print(json.dumps(dict(stage='field_corr', **{k: float(_trf[k]['value']) for k in (
            'field_corr_rho_sa', 'field_corr_rho_r', 'field_corr_rho_k', 'field_corr_rho_sj', 'field_corr_cost_sa', 'field_corr_cost_r', 'field_corr_cost_k', 'field_corr_cost_sj') if k in _trf})), flush=True)
    if a.grad_sites:   # which coordinates carry the gradient at --init (kink diagnostic), plus one-sided step checks
        g = np.asarray(jax.grad(lambda x: parts(x)[0])(jnp.asarray(x0)))
        names = list(coords.names) + ([] if a.fix_sigma else ['log_sigma']) + (['route_mean'] if a.route_mean else [])
        sizes = [int(np.asarray(coords.initial[k]).size) for k in coords.names] + [1] * (len(names) - len(coords.names))
        bnd = np.cumsum([0] + sizes); f0v = float(parts(jnp.asarray(x0))[0])
        np.savez(a.out / 'grad.npz', g=g, x0=np.asarray(x0), names=np.asarray(names), bnd=bnd)   # code_mv 11-13: full gradient
        _nf = [(names[i], int((~np.isfinite(g[bnd[i]:bnd[i + 1]])).sum())) for i in range(len(names)) if not np.isfinite(g[bnd[i]:bnd[i + 1]]).all()]
        print(json.dumps(dict(stage='nonfinite_grad_sites', sites=_nf, n_total=int((~np.isfinite(g)).sum()), n_x=int(g.size), n_named=int(bnd[-1]))), flush=True)
        order = np.argsort([-np.abs(g[bnd[i]:bnd[i + 1]]).max() for i in range(len(names))])
        _k0 = bnd[order[0]] + int(np.argmax(np.abs(g[bnd[order[0]]:bnd[order[0] + 1]])))   # objective parts at x and x - 1e-6 e_k
        _e0 = np.zeros_like(x0); _e0[_k0] = 1e-6
        _i0 = info(jnp.asarray(x0)); _i1 = info(jnp.asarray(x0 - _e0))
        _d0 = {k: float(v) for k, v in _i0[0].items()}; _d1 = {k: float(v) for k, v in _i1[0].items()}
        _de = np.abs(np.asarray(_i1[1]) - np.asarray(_i0[1])); _top = np.argsort(-_de)[:5]
        print(json.dumps(dict(stage='route_jump', routes=[int(r) for r in _top], de=[round(float(_de[r]), 4) for r in _top],
                              e0=[round(float(np.asarray(_i0[1])[r]), 3) for r in _top], n_rows=[int(np.sum(np.asarray(idc)[np.asarray(on)] == r)) for r in _top])), flush=True)
        print(json.dumps(dict(stage='parts_jump', coord=int(_k0), f0=f0v, f_back=float(parts(jnp.asarray(x0 - _e0))[0]),
                              diff={k: _d1[k] - _d0[k] for k in _d0 if abs(_d1[k] - _d0[k]) > 1e-3})), flush=True)
        rows = []
        for i in order[:10]:
            gi = g[bnd[i]:bnd[i + 1]]; j = int(np.argmax(np.abs(gi))); k = bnd[i] + j
            fd = {}
            for h in (1e-6, 1e-4):
                e = np.zeros_like(x0); e[k] = h
                fd[str(h)] = [round((float(parts(jnp.asarray(x0 + e))[0]) - f0v) / h, 2), round((f0v - float(parts(jnp.asarray(x0 - e))[0])) / h, 2)]
            rows.append(dict(site=names[i], size=sizes[i], grad=float(gi[j]), at=j, fd_fwd_back=fd))
            print(json.dumps(rows[-1]), flush=True)
        (a.out / 'grad_sites.json').write_text(json.dumps(dict(objective=f0v, rows=rows), indent=1) + '\n')
        return
    if a.agh:   # LAPLACE ACCURACY (review item 5): per-route adaptive Gauss-Hermite vs Laplace at --init
        xj = jnp.asarray(x0)
        # 2026-11-10 (audit A3-11): drop the unconstrained tail blocks first, in parts()' order, or the coordinate split fails
        _n_tail = ((1 if a.route_skew else 0) + ((4 if a.specimen_counts else 3) if spc is not None else 0)
                   + (2 if nat is not None else 0) + (ywg['n'] if ywg is not None else 0)
                   + (ccnt['npar'] if ccnt is not None else 0) + (12 if bbl is not None else 0) + (3 if crate is not None else 0))
        xj = xj[:xj.size - _n_tail]
        xx, m = (xj[:-1], xj[-1]) if a.route_mean else (xj, 0.)
        xs, lsg = (xx, jnp.log(sigma0)) if a.fix_sigma else (xx[:-1], xx[-1])
        sg = jnp.exp(lsg)
        lp, trace = log_density(array_model, (), {'arrays': arrays}, coords.constrain(xs))
        mu0 = jnp.where(trn, trace['expected_obs']['value'], 1.)
        kap = trace['obs_conc_kappa']['value'] if kappa_on else 0.
        phib = jnp.where(trn, trace['obs_concentration']['value'], 1.) / (jnp.power(ap.smooth_mu_floor(mu0), kap) if kappa_on else 1.)
        _, e, H, _, _, _ = laplace(mu0, phib, kap, sg, m)
        seg = lambda v: jax.ops.segment_sum(jnp.where(on, v, 0.), idc, num_segments=n_route)
        fr = lambda ee: seg(w * row_ll(jnp.where(on, m + sg * ee[idc], 0.), mu0, phib, kap))   # per-route log-lik
        nrow = np.asarray(seg(w * 1.))
        Hp = H + 1.; s = 1. / jnp.sqrt(Hp)
        lap = fr(e) - .5 * e ** 2 - .5 * jnp.log(Hp)                         # log marginal per route (Laplace)
        out = dict(init=str(a.init), sigma=float(sg), n_route_with_rows=int((nrow > 0).sum()))
        for K in (a.agh, 2 * a.agh):
            xk, wk = np.polynomial.hermite_e.hermegauss(K)                    # weight exp(-x^2/2); sum wk = sqrt(2 pi)
            terms = jnp.stack([fr(e + s * float(xi)) - .5 * (e + s * float(xi)) ** 2 + .5 * float(xi) ** 2 + np.log(wi)
                               for xi, wi in zip(xk, wk)])
            agh = jnp.log(s) - .5 * np.log(2 * np.pi) + jax.scipy.special.logsumexp(terms, axis=0)
            d = np.asarray(agh - lap)[nrow > 0]
            out[f'K{K}'] = dict(total_agh_minus_laplace=float(d.sum()), abs_q50_q90_q99_max=[float(v) for v in np.quantile(np.abs(d), [.5, .9, .99, 1.])],
                                n_abs_gt_0p1=int((np.abs(d) > .1).sum()))
            dd = np.asarray(agh - lap)
        # where are the biggest errors: by rows per route and by share of zeros
        yz = np.asarray(seg(w * (y == 0)))
        big = np.argsort(-np.abs(dd))[:10]
        out['worst'] = [dict(route=int(i), diff=float(dd[i]), n_rows=float(nrow[i]), zero_share=float(yz[i] / max(nrow[i], 1)),
                             e_star=float(e[i]), H=float(H[i])) for i in big]
        for lo, hi in ((1, 3), (3, 10), (10, 30), (30, 1e9)):
            mk = (nrow >= lo) & (nrow < hi)
            out[f'rows_{lo}_{int(min(hi, 999))}'] = dict(n=int(mk.sum()), sum_diff=float(dd[mk].sum()), mean_abs=float(np.abs(dd[mk]).mean()) if mk.any() else None)
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / 'agh_check.json').write_text(json.dumps(out, indent=1) + '\n')
        print(json.dumps(out, indent=1), flush=True)
        return
    _DD = None
    if getattr(ap, 'DROP_DEAD', False):   # patch_pars2: unread tail slots leave the coordinate vector (held at their x0 values)
        _nfull = int(np.asarray(x0).size); _end = _nfull
        _end -= 1 if a.route_skew else 0
        _end -= (4 if a.specimen_counts else 3) if spc is not None else 0
        _dead = []
        if nat is not None:
            _end -= 2
            if a.natal_gamma_fixed is not None:               # natal.gamma_raw: gamma = --natal_gamma_fixed, no prior on the slot
                _dead.append(_end)
            if bool(getattr(ap, 'ENCOUNTER_TYPE', False)):    # natal.g_adult: records-only adult stay factor removed (no prior)
                _dead.append(_end + 1)
        _end -= ywg['n'] if ywg is not None else 0
        if ccnt is not None:
            _end -= ccnt['npar']
            if ccnt['has_gam'] and ccnt.get('gam_fixed') is not None:   # cbc_counts[3]: drift fixed, no prior on the slot
                _dead.append(_end + 3)
        _dead = sorted(_dead); _keep = np.array([i for i in range(_nfull) if i not in _dead])
        _full = jnp.asarray(np.asarray(x0, np.float64)); _keepj = jnp.asarray(_keep); _p0 = parts

        def parts(x, e_init=None, arr=None, apc=None):
            _ = (log_density, arrays, ccnt, nat, spc, ywg, crate, bbl)   # main()'s own cells (rf_jvp / element_labels read them)
            return _p0(_full.at[_keepj].set(x), e_init, arr, apc)
        parts._keep = _keep; parts._nfull = _nfull; parts._fixed = _dead
        _DD = (_full, _keepj)
        x0 = np.asarray(x0, np.float64)[_keep]
        print(json.dumps(dict(stage='drop_dead_tail', dropped=_dead, values=[float(_full[i]) for i in _dead], n_full=_nfull,
                              n=int(x0.size))), flush=True)
    if a.hmc:   # NUTS on the embedded-Laplace marginal posterior (route effects integrated out per route)
        run_hmc(a, parts, coords, x0, jax, jnp, info, sig_cfg, t0)
        return
    if a.is_draws > 0:   # Laplace approximation + Pareto-smoothed importance sampling on the same target
        run_is(a, parts, coords, x0, jax, jnp, t0)
        return
    if a.curv_profile > 0:   # curvature profile along the extreme Hessian directions (HMC-geometry diagnostic)
        run_curv(a, parts, coords, x0, jax, jnp, t0)
        return
    if a.hessian_only:   # the whole posterior curvature at this point: 146 coordinates, so the dense Hessian is cheap
        names = list(coords.names) + ([] if a.fix_sigma else ['log_sigma']) + (['route_mean'] if a.route_mean else [])
        sizes = [int(np.asarray(coords.initial[k]).size) for k in coords.names] + ([] if a.fix_sigma else [1]) + ([1] if a.route_mean else [])
        bounds = np.cumsum([0] + sizes)
        obj = lambda x: parts(x)[0]
        gfun = jax.grad(obj)                                    # column-by-column HVPs: a vmapped hessian needs ~8 GB
        hvp1 = jax.jit(lambda x, v: jax.jvp(gfun, (x,), (v,))[1])
        xj = jnp.asarray(x0); I = np.eye(x0.size)
        Hm = np.stack([np.asarray(hvp1(xj, jnp.asarray(I[i])), np.float64) for i in range(x0.size)], 1); Hm = .5 * (Hm + Hm.T)
        g = np.asarray(jax.grad(obj)(jnp.asarray(x0)))
        ev, V = np.linalg.eigh(Hm)
        def shares(v):
            sh = [(names[i], float((v[bounds[i]:bounds[i + 1]] ** 2).sum())) for i in range(len(names))]
            return [(k, round(x, 3)) for k, x in sorted(sh, key=lambda t: -t[1])[:5] if x > .02]
        diag = {names[i]: float(np.diag(Hm)[bounds[i]:bounds[i + 1]].max()) for i in range(len(names))}
        out = dict(init=str(a.init), n=int(x0.size), grad_max=float(np.abs(g).max()), n_negative=int((ev < 0).sum()),
                   eig_max=float(ev[-1]), eig_min=float(ev[0]), condition=float(ev[-1] / max(ev[0], 1e-300)) if ev[0] > 0 else None,
                   eig_all=[float(x) for x in ev],
                   top=[dict(eig=float(ev[-1 - i]), sites=shares(V[:, -1 - i])) for i in range(6)],
                   bottom=[dict(eig=float(ev[i]), sites=shares(V[:, i])) for i in range(8)],
                   site_max_diag=dict(sorted(diag.items(), key=lambda t: -t[1])))
        (a.out / 'hessian.json').write_text(json.dumps(out, indent=1) + chr(10))
        np.savez_compressed(a.out / 'hessian.npz', H=Hm, eig=ev, V=V, names=np.asarray(names), bounds=bounds)
        print(json.dumps({k: out[k] for k in ('n', 'grad_max', 'n_negative', 'eig_max', 'eig_min', 'condition')}), flush=True)
        return
    trace_f = (a.out / 'trace.jsonl').open('x')
    best = {'objective': float('inf')}
    n = {'f': 0, 'it': 0}

    def save(x):
        d, e = info(jnp.asarray(x)); sg = float(d['sigma'])
        if _DD is not None:   # patch_pars2: back to the full layout (dropped tail slots at their start values)
            x = np.asarray(_DD[0].at[_DD[1]].set(jnp.asarray(x)))
        xrk = None
        if a.route_skew:
            x, xrk = x[:-1], np.asarray(x[-1:])
        xsp = None
        if spc is not None:
            _nsp = 4 if a.specimen_counts else 3
            x, xsp = x[:-_nsp], np.asarray(x[-_nsp:])
        xn = None
        if nat is not None:
            x, xn = x[:-2], np.asarray(x[-2:])
        xw = None
        if ywg is not None:
            x, xw = x[:-ywg['n']], np.asarray(x[-ywg['n']:])
        vals_cc = None
        if ccnt is not None:
            vals_cc = np.asarray(x[-ccnt['npar']:]); x = x[:-ccnt['npar']]
        vals_bbl = np.asarray(x[-12:]) if bbl is not None else None
        x = x[:-12] if bbl is not None else x
        x = x[:-3] if crate is not None else x
        xs = x[:-1] if a.route_mean else x
        xs = xs if a.fix_sigma else xs[:-1]
        vals = {k: np.asarray(v) for k, v in coords.constrain(jnp.asarray(xs)).items()}
        vals['observer_route_eps'] = (np.asarray(e) * sg + float(d['route_mean'])) / sig_cfg
        vals['laplace_route_mean'] = np.asarray(float(d['route_mean']))
        vals['laplace_route_sigma'] = np.asarray(sg)
        if 'nest_mean_delta_live' in vals:   # patch_pars2: full-layout copy (dropped columns 0) for readers of nest_mean_delta
            _lv = [i for i in range(int(np.asarray(sb.data['nest_X']).shape[-1])) if i not in ap._NEST_MEAN_DEAD]
            vals['nest_mean_delta'] = np.zeros(int(np.asarray(sb.data['nest_X']).shape[-1])); vals['nest_mean_delta'][_lv] = vals['nest_mean_delta_live']
        if vals_cc is not None:
            vals['laplace_cbc_counts'] = vals_cc
        if vals_bbl is not None:
            vals['laplace_bbl'] = vals_bbl
        if xn is not None:
            vals['laplace_natal'] = xn
        if xsp is not None:
            vals['laplace_specimens'] = xsp
        if xrk is not None:
            vals['laplace_route_skew'] = xrk
        if xw is not None:
            vals['laplace_year_wiggle_x'] = xw
            vals['laplace_year_wiggle_E'] = np.asarray(wiggle(jnp.asarray(xw))[0]); vals['laplace_year_wiggle_s'] = np.asarray(np.exp(xw[-1]))
        if crate is not None:
            vals['laplace_route_cbc_rate'] = np.asarray([float(d['cbc_s']), float(d['cbc_p']), float(d['cbc_logphi'])])
        tmp = a.out / 'best_params.tmp.npz'; np.savez_compressed(tmp, **vals); tmp.replace(a.out / 'best_params.npz')
        _snap = [int(v) for v in os.environ.get('HOUFIN_SNAP_ITERS', '').split(',') if v.strip()]   # patch_snap (screen 12-03)
        if _snap and n['it'] in _snap and not (a.out / f"best_params_it{n['it']}.npz").exists():
            import shutil as _sh_snap; _sh_snap.copyfile(a.out / 'best_params.npz', a.out / f"best_params_it{n['it']}.npz")
        return d, e

    def fun(x):
        v, g = vg(jnp.asarray(x)); v, g = float(v), np.asarray(g, np.float64)
        if not (np.isfinite(v) and np.isfinite(g).all()):
            return np.inf, np.zeros_like(x)
        n['f'] += 1
        if v < best['objective']:
            best.update(objective=v, x=np.array(x), gnorm=float(np.linalg.norm(g)), gmax=float(np.abs(g).max()))
        return v, g

    def callback(xk, *args):
        n['it'] += 1
        if a.laplace_warm:      # next iteration's inner solve starts from this accepted point's route effects
            _E['e'] = jnp.asarray(info(jnp.asarray(best['x']))[1])
        if n['it'] % 10 and n['it'] > 3:
            return
        d, e = save(best['x'])
        row = dict(iteration=n['it'], objective=best['objective'], **{k: float(v) for k, v in d.items()},
                   route_sd=float(np.std(np.asarray(e)) * float(d['sigma'])), grad_l2=best.get('gnorm'), grad_max=best.get('gmax'),
                   f_evals=n['f'], sec=round(time.time() - t0, 1))
        trace_f.write(json.dumps(row) + '\n'); trace_f.flush(); print(json.dumps(row), flush=True)

    if a.perturb > 0:
        _nc = int(np.asarray(coords.x0).size)
        x0 = np.array(x0, np.float64); x0[:_nc] += a.perturb * np.random.default_rng(a.seed).standard_normal(_nc)
        print(json.dumps(dict(stage='perturb', sd=a.perturb, n=_nc, seed=a.seed)), flush=True)
    d0, _ = info(jnp.asarray(x0))
    print(json.dumps(dict(stage='info0', **{k: float(v) for k, v in d0.items()})), flush=True)
    f0, _ = fun(x0)
    print(json.dumps(dict(stage='start', objective=f0, n=int(x0.size), sigma0=sigma0, **{k: float(v) for k, v in d0.items()},
                          sec=round(time.time() - t0, 1))), flush=True)
    if a.fd_check > 0:   # code_mv: directional derivative (autodiff) vs central finite difference, random unit directions
        _rng = np.random.default_rng(7); _, g0 = fun(np.array(x0))
        f0b, _ = fun(np.array(x0)); print(json.dumps(dict(stage='fd_repeat', f0=f0, f0_again=f0b, diff=f0b - f0)), flush=True)
        _gi = np.argsort(-np.abs(g0))
        for _k in range(a.fd_check):
            if _k == 0:      # steepest direction
                v = g0 / np.linalg.norm(g0)
            else:            # single coordinates, from the largest gradient components down
                v = np.zeros(x0.size); v[_gi[_k - 1]] = 1.0
            fp, _ = fun(np.array(x0) + a.fd_h * v); fm, _ = fun(np.array(x0) - a.fd_h * v)
            fd = (fp - fm) / (2 * a.fd_h); ad = float(np.dot(g0, v))
            print(json.dumps(dict(stage='fd_check', k=_k, autodiff=ad, finite_diff=fd, abs_err=abs(ad - fd), rel_err=abs(ad - fd) / max(abs(fd), 1e-12),
                                  f_plus_minus_f0=[fp - f0, fm - f0])), flush=True)
        _off = np.cumsum([0] + [int(np.asarray(coords.initial[_nm]).size) for _nm in coords.names])
        for _nm in [s for s in a.fd_names.split(',') if s]:   # named model sites (first element), e.g. a newly added parameter
            v = np.zeros(x0.size)   # 'idx:N' = raw position N of x (negative from the end: the extra blocks, e.g. CBC)
            v[int(_nm[4:]) if _nm.startswith('idx:') else _off[list(coords.names).index(_nm)]] = 1.0
            _nm = _nm + (f' (x0 {float(np.dot(np.asarray(x0), v)):.6g})' if _nm.startswith('idx:') else '')
            fp, _ = fun(np.array(x0) + a.fd_h * v); fm, _ = fun(np.array(x0) - a.fd_h * v)
            fd = (fp - fm) / (2 * a.fd_h); ad = float(np.dot(g0, v))
            print(json.dumps(dict(stage='fd_check', site=_nm, autodiff=ad, finite_diff=fd, abs_err=abs(ad - fd),
                                  rel_err=abs(ad - fd) / max(abs(fd), 1e-12))), flush=True)
        return
    if a.newton_tr:
        res = run_newton(a, fun, best, n, parts, _E, jax, jnp, save, trace_f, t0)
    elif a.precond_stiff or a.precond_full:
        res = run_precond(a, fun, callback, best, n, x0, parts, _E, vg, jax, jnp, minimize, t0)
    else:
        res = minimize(fun, x0, jac=True, method='L-BFGS-B', callback=callback,
                       options=dict(maxiter=a.maxiter, maxcor=a.maxcor, maxls=40, ftol=1e-12, gtol=1e-4))
        # code_mv 2026-11-13 (user-approved): refresh the adult banding constants from the CURRENT state and continue, until a
        # refresh changes the objective by < .05 nat (or 6 rounds / the iteration budget), so one segment ends at the mode of the
        # model with consistent constants (no stale-constant _c2 step)
        _ncr = int(np.asarray(coords.x0).size)
        for _round in range(6):
            if nat is None or a.maxiter - n['it'] <= 0:
                break
            _xb = np.array(best['x'])
            _, _trb = log_density(array_model, (), {'arrays': arrays}, coords.constrain(jnp.asarray(_xb[:_ncr])))
            _new = jnp.asarray(nat['NLK'].adult_departure_constants(_trb, nat['cache'], nat['T'], nat['sel'], t_offset=a.natal_t_offset))
            _old_f = best['objective']; _AP['p'] = _new; nat['adult_pa'] = _new
            best['objective'] = np.inf; f_ref, _ = fun(_xb)
            print(json.dumps(dict(stage='adult_constants_refresh', round=_round + 1, objective_before=float(_old_f),
                                  objective_after=float(f_ref), change=float(f_ref - _old_f), it=n['it'])), flush=True)
            if abs(f_ref - _old_f) < .05:
                break
            res = minimize(fun, _xb, jac=True, method='L-BFGS-B', callback=callback,
                           options=dict(maxiter=max(a.maxiter - n['it'], 1), maxcor=a.maxcor, maxls=40, ftol=1e-12, gtol=1e-4))
    d, e = save(best['x'])
    out = dict(objective=best['objective'], **{k: float(v) for k, v in d.items()}, route_sd=float(np.std(np.asarray(e)) * float(d['sigma'])),
               gradient_l2=best['gnorm'], gradient_max=best['gmax'], iterations=n['it'], f_evals=n['f'], message=str(res.message),
               success=bool(res.success), start_objective=f0, init=str(a.init), config=os.environ.get('AGE_MODEL_CONFIG'),
               fixed_sites=fixed, fix_sigma=a.fix_sigma, sigma0=sigma0, seconds=round(time.time() - t0),
               code_md5=code_md5())   # audit A5-10: which code produced this fit
    (a.out / 'result.json').write_text(json.dumps(out, indent=1) + '\n'); print(json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
