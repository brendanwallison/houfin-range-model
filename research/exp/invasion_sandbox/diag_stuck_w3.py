"""diag_stuck_w3.py (11-29): why is W3_R2's stage-27 population stuck on one point, and do delayed rejection (DR) or step jitter
move it? Reuses laplace_fit_smc_pws8.py unchanged (imported; its run_hmc is replaced by run_diag). Target, reduction (SMC_FIX_TAIL),
reference whitening (smc_mass.npz: re-optimised x0, floored eigen-whitening, cal_s), Evaluator, PsiFn, lw_shrink, metric and
move_batch are the driver's own objects. Nothing under the SMC run directory is written.

Steps
 1. identity: recompute U for the stuck point and 3 healthy particles of the stage-27 state; REFUSE if any differs by > 1e-3.
 2. location: named coordinates where the stuck point is most extreme vs the healthy particles (z in cloud-sd units) and its
    largest whitened components; per-term breakdown of the potential (parts() term dict) at the stuck point vs a healthy particle.
 3. moves: from the stuck point, from its stage-20 parent (the far particle it came from) and from 2 healthy particles, run
    DIAG_NTRY one-sweep HMC moves under three settings with the driver's stage-27 metric (Ledoit-Wolf covariance of the saved
    particles, equal weights, + the w_scale_raw preconditioning) and step h of the state:
      base   = as the run (DR off, no jitter)
      dr     = SMC_DR=1 (second stage at h/DRK, DRK=5, as implemented)
      jitter = step multiplier exp(U(log .05, 0)) on every move (JMIN .05, JFULL 0)
    and the same three with the metric rebuilt from DISTINCT particles only ('dedup' variants), to see whether the copies'
    collapse of the covariance is what freezes everything. Reported: accept rate, non-finite count, and for the first non-finite
    trajectory of each start: leapfrog step, and the named coordinates with non-finite gradient.
Env: DIAG_SRC (default runs/final/SMC_W3_R2), DIAG_OUT (runs/final/DIAG_STUCK_W3), DIAG_NTRY (6), DIAG_STATE (states/stage_27.npz),
DIAG_PARENT (states/stage_20.npz), DIAG_HOURS (1.6).
"""
import json, os, sys, time, shutil
from pathlib import Path
import numpy as np

sys.path.insert(0, '/work/07980/bwa386/ls6/houfin/research/takeover_claude/hmc')
import laplace_fit_smc_pws8 as D
L = D.L
B = '/work/07980/bwa386/ls6/houfin/research/takeover_claude'


def run_diag(a, parts_full, coords, x0_full, jax, jnp, info, sig_cfg, t0):
    src = Path(os.environ.get('DIAG_SRC', f'{B}/runs/final/SMC_W3_R2')); out = Path(os.environ.get('DIAG_OUT', f'{B}/runs/final/DIAG_STUCK_W3'))
    out.mkdir(parents=True, exist_ok=True); NTRY = int(os.environ.get('DIAG_NTRY', 6)); HOURS = float(os.environ.get('DIAG_HOURS', 1.6))
    log = lambda row: (open(out / 'diag_trace.jsonl', 'a').write(json.dumps(row, default=str) + '\n'), print(json.dumps(row, default=str), flush=True))
    T0 = time.time()
    labs_full, lok = D.element_labels(coords, parts_full, a, int(np.asarray(x0_full).size))
    parts, x0 = D._maybe_reduce(a, parts_full, coords, x0_full, jnp)
    keep = getattr(parts, '_keep', np.arange(len(labs_full))); labs = [labs_full[i] for i in keep]
    n = int(np.asarray(x0).size)
    tg = D.build_target(a, parts, coords, jax, jnp); big, small = tg['big'], tg['small']
    shutil.copy2(src / 'smc_mass.npz', out / 'mass_copy.npz'); zm = dict(np.load(out / 'mass_copy.npz'))
    FLOOR = float(os.environ.get('SMC_FLOOR', 1.0))
    V, ev = zm['eig_V'], zm['eig_ev']; Lw = V / np.sqrt(np.maximum(np.abs(ev), FLOOR))[None, :]
    if 'cal_s' in zm: Lw = Lw * np.asarray(zm['cal_s'])[None, :]
    xc = np.asarray(zm['x0'], np.float64); U0 = float(tg['pot'](jnp.asarray(xc), big))
    evl = D.Evaluator(tg, jax, jnp, xc, Lw, U0, True); psi = D.PsiFn(dict(kind='gauss', S0=1.0))
    zs = dict(np.load(src / os.environ.get('DIAG_STATE', 'states/stage_27.npz'))); zp = dict(np.load(src / os.environ.get('DIAG_PARENT', 'states/stage_20.npz')))
    u, Uv, b, h, stage = zs['u'], zs['U'], float(zs['b']), float(zs['h']), int(zs['stage']); N = u.shape[0]
    X = xc[None] + u @ Lw.T
    dev = float(np.abs(X - zs['x']).max())
    key = np.round(Uv, 6); vals, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    gS = int(np.argmax(cnt)); S = np.where(inv == gS)[0]; H = np.where(cnt[inv] == 1)[0]
    i_s = int(S[0]); hl = [int(H[k]) for k in np.argsort(Uv[H])[[0, len(H) // 2, -1]]]
    # parent = the stage-20 particle with the largest |u|^2 (it moved onto the stuck point at stage 21)
    up = zp['u']; i_p = int(np.argmax((up ** 2).sum(1)))
    chk = [(i, float(Uv[i]), evl.Ux(u[i])) for i in [i_s] + hl] + [('parent', float(zp['U'][i_p]), evl.Ux(up[i_p]))]
    md = max(abs(p - q) for _, p, q in chk)
    log(dict(stage='diag_setup', b=b, h=h, smc_stage=stage, N=N, n=n, labels_ok=lok, x_map_dev=dev, stuck_copies=int(len(S)),
             U_check=chk, U_check_maxdiff=md, sec=round(time.time() - T0)))
    if md > 1e-3:
        raise SystemExit(f'diag REFUSE: recomputed U differs by {md:.3g} (different target / env)')
    # ---------------- location
    Xh = X[H]; mu, sd = Xh.mean(0), np.maximum(Xh.std(0), 1e-12); z = (X[i_s] - mu) / sd
    top = np.argsort(-np.abs(z))[:25]
    sd_lap = np.sqrt((Lw ** 2).sum(1))
    log(dict(stage='diag_location', stuck_r2=float((u[i_s] ** 2).sum()), healthy_r2_q=[float(np.percentile((u[H] ** 2).sum(1), q)) for q in (5, 50, 95)],
             top_cloud_z=[(labs[j], round(float(X[i_s][j]), 4), round(float(mu[j]), 4), round(float(sd[j]), 4), round(float(z[j]), 2),
                           round(float((X[i_s][j] - xc[j]) / sd_lap[j]), 2)) for j in top],
             top_whitened=[(int(k), round(float(u[i_s][k]), 2)) for k in np.argsort(-np.abs(u[i_s]))[:10]],
             parent_top=[(labs[j], round(float(zp['x'][i_p][j]), 4), round(float((zp['x'][i_p][j] - mu[j]) / sd[j]), 2)) for j in np.argsort(-np.abs((zp['x'][i_p] - mu) / sd))[:15]]))
    def terms(x):
        o, d, e = parts(jnp.asarray(x), None, {**small, **big})
        return {k: float(np.asarray(v)) for k, v in d.items() if np.ndim(v) == 0}, float(o)
    try:
        ts, os_ = terms(X[i_s]); th, oh = terms(X[hl[1]])
        diff = sorted(((k, ts[k] - th.get(k, np.nan), ts[k], th.get(k)) for k in ts), key=lambda r: -abs(r[1]) if np.isfinite(r[1]) else 0)
        log(dict(stage='diag_terms', obj_stuck=os_, obj_healthy=oh, largest_term_diffs=[(k, round(dv, 3), round(a_, 3), None if b_ is None else round(b_, 3)) for k, dv, a_, b_ in diff[:25]]))
    except Exception as ex:
        log(dict(stage='diag_terms_failed', err=repr(ex)[:300]))
    # ---------------- moves
    PD = None
    if os.environ.get('SMC_PRECOND_GROUPS', '').strip():
        PD, _ = D.precond_setup(labs, Lw, D.parse_precond())
    SDF, RWLMIN = float(os.environ.get('SMC_SDFLOOR', .25)), float(os.environ.get('SMC_RW_LMIN', .05))
    Sig_all = D.lw_shrink(u, np.ones(N), SDF ** 2, RWLMIN)[0]
    _, first = np.unique(np.round(u, 12), axis=0, return_index=True); ud = u[np.sort(first)]
    Sig_dd = D.lw_shrink(ud, np.ones(len(ud)), SDF ** 2, RWLMIN)[0]
    for nm, Sg in (('all', Sig_all), ('dedup', Sig_dd)):
        e_ = np.linalg.eigvalsh(Sg); log(dict(stage='diag_metric', which=nm, n_rows=int(len(u) if nm == 'all' else len(ud)), cond=float(e_[-1] / e_[0]), eig_min=float(e_[0]), eig_max=float(e_[-1])))
    starts = [('stuck', u[i_s], float(Uv[i_s])), ('parent20', up[i_p], float(zp['U'][i_p]))] + [(f'healthy{k}', u[i], float(Uv[i])) for k, i in enumerate(hl[:2])]
    configs = [('base', dict(DR=False, JMIN=1.0, JFULL=.5)), ('dr', dict(DR=True, JMIN=1.0, JFULL=.5)), ('jitter', dict(DR=False, JMIN=.05, JFULL=0.0))]
    LF = int(os.environ.get('SMC_LF', 40)); res_all = []
    for mname, Sg in (('all', Sig_all), ('dedup', Sig_dd)):
        for cname, cf in configs:
            for sname, us, Us in starts:
                if time.time() - T0 > HOURS * 3600:
                    log(dict(stage='diag_time_limit')); return
                acc = nonf = 0; dHs = []; moved_r2 = []
                for t in range(NTRY):
                    ctx = dict(seed=9301, stage=1000 + t, b=b, LF=LF, n=n, MOVE='hmc', JMIN=cf['JMIN'], JFULL=cf['JFULL'], DR=cf['DR'],
                               DRK=int(os.environ.get('SMC_DR_K', 5)), DRLMAX=10 ** 9, Sigma=Sg, h=h, sweep_key=t)
                    if PD is not None: ctx['precond_D'] = PD
                    ts_ = time.time(); r = D.move_batch([(0, us.copy(), Us)], ctx, evl, psi)[0]
                    acc += int(r['acc']); nonf += int(r['nonfin']); dHs.append(r['dH'] if np.isfinite(r['dH']) else None)
                    if r['acc']: moved_r2.append(round(float((r['u'] ** 2).sum()), 1))
                row = dict(stage='diag_moves', metric=mname, config=cname, start=sname, U_start=Us, tries=NTRY, accepted=acc, nonfinite_first_stage=nonf,
                           dH=dHs, accepted_r2=moved_r2, sec_per_try=round((time.time() - ts_), 1))
                log(row); res_all.append(row)
    # ---------------- first non-finite step from the stuck point (base metric 'all'), named
    met = D.metric_from_ctx(dict(Sigma=Sig_all, precond_D=PD) if PD is not None else dict(Sigma=Sig_all))
    rng = D.prng(9301, 7); p = met.draw_p(rng, n); q = u[i_s].copy()
    gphi = lambda v: (lambda Ug: ((1 - b) * psi.grad(v) + b * Ug[1], Ug[0]))(evl.vgx(v))
    g, _ = gphi(q); p = p - .5 * h * g
    for l in range(LF):
        q = met.qstep(q, p, h); Uq, gx = evl._vg(jnp.asarray(xc + Lw @ q), big); Uq = float(Uq); gx = np.asarray(gx, np.float64)
        if not np.isfinite(Uq) or not np.all(np.isfinite(gx)):
            bad = [labs[j] for j in np.where(~np.isfinite(gx))[0][:20]]
            xq = xc + Lw @ q; zq = (xq - mu) / sd
            log(dict(stage='diag_first_nonfinite', step=l, U_finite=bool(np.isfinite(Uq)), n_grad_nonfinite=int((~np.isfinite(gx)).sum()), grad_nonfinite_coords=bad,
                     moved_most=[(labs[j], round(float(xq[j] - X[i_s][j]), 4), round(float(zq[j]), 2)) for j in np.argsort(-np.abs(xq - X[i_s]))[:12]]))
            break
        g = (1 - b) * psi.grad(q) + b * (Lw.T @ gx); p = p - h * g
    else:
        log(dict(stage='diag_first_nonfinite', step=None, note='this trajectory stayed finite'))
    log(dict(stage='diag_done', hours=round((time.time() - T0) / 3600, 2)))


L.run_hmc = run_diag
if __name__ == '__main__':
    sys.argv = ['laplace_fit_diag.py'] + sys.argv[1:]
    L.main()
