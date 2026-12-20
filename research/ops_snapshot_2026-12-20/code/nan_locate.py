"""Locate the non-finite potential next to chain S1116pkf_B's draw 8 (typical-set study 11-16: every step size hits a non-finite
potential within a short distance). Reproduces the study's trajectory for that point exactly (same draws, same RNG sequence:
per point one Lanczos start vector then one momentum), runs leapfrog at TS_EPS (.002) until the potential is non-finite, bisects
between the last finite and first non-finite position, and reports: which objective terms are non-finite (parts()' term dict),
the full term breakdown at the last finite point, the HMC-specific pieces (log-Jacobian, log_sigma, tail priors), and the
constrained parameters that changed most from the draw. Usage as typical_study.py (same env: TS_DRAWS, TS_MASS, TS_NPTS)."""
import json, os, sys, glob
from pathlib import Path
import numpy as np
import laplace_fit_diag as L


def _rows_seq(jax, jnp, f, x, cols):
    """Jacobian rows of vector f at x, restricted to columns cols, one row at a time: a single jitted grad of f(x)[i] with the
    row index as a traced argument (compiles once; each row = one forward + backward pass). Not vmapped jacrev (OOMed a 40 GB
    A100) and not a jitted vjp pullback (bakes the residuals in as constants: host bad_alloc)."""
    n_out = int(jax.eval_shape(f, x).shape[0])
    gi = jax.jit(jax.grad(lambda xx, i: f(xx)[i]))
    R = np.zeros((n_out, len(cols)))
    for i in range(n_out):
        R[i] = np.asarray(gi(x, jnp.int32(i)))[cols]
    return R


def run_nan(a, parts, coords, x0, jax, jnp, info, sig_cfg, t0):
    fv = dict(zip(parts.__code__.co_freevars, (c.cell_contents for c in parts.__closure__)))
    arrays = fv['arrays']; thr = max(float(a.arg_min_mb), 0.) * 2 ** 20
    bigk = sorted(k for k, v in arrays.items() if getattr(v, 'nbytes', 0) >= thr)
    small = {k: v for k, v in arrays.items() if k not in bigk}; big = {k: jax.device_put(arrays[k]) for k in bigk}
    nc = int(np.asarray(coords.x0).size); n = int(np.asarray(x0).size)
    _tp = [tuple(float(v) for v in t.split(':')) for t in os.environ.get('HMC_TAIL_PRIOR', '').split(',') if t.strip()]
    def pieces(x, bg):
        xs, lsg = x[:nc], x[nc]
        _pp = sum(.5 * ((x[nc + 1 + int(i)] - mu) / sd) ** 2 for i, mu, sd in _tp) if _tp else 0.0
        out = parts(x, None, {**small, **bg})
        return out, coords.log_jacobian(xs), lsg, _pp
    def potential_b(x, bg):
        out, lj, lsg, pp = pieces(x, bg); return out[0] - lj - lsg + pp
    vg = jax.jit(jax.value_and_grad(potential_b))
    if os.environ.get('NL_POINT'):                      # debug_nans mode: evaluate value+grad at a saved failing point, op-by-op on NaN
        import traceback
        xb_ = jnp.asarray(np.load(os.environ['NL_POINT'])['hi'])
        v0, g0 = vg(xb_, big); g0 = np.asarray(g0)
        print(json.dumps(dict(stage='nan_point_check', value=float(v0), bad=[int(j) for j in np.flatnonzero(~np.isfinite(g0))][:20])), flush=True)
        if os.environ.get('NL_COT'):                    # gradient of the full potential w.r.t. the kernel outputs (values unchanged)
            apm = next(m for m in list(sys.modules.values()) if m is not None and hasattr(m, '_learned_kernels_continental') and hasattr(m, '_lk_pathop'))
            o_lk, o_po = apm._learned_kernels_continental, apm._lk_pathop
            REP = {}
            def lk_rep(data, prior_scale=1.0):
                r = o_lk(data, prior_scale); return {**r, **REP.get('lk', {})}
            def po_rep(data, lkc):
                r = o_po(data, lkc)
                if 'po' in REP:
                    for tg in ('j', 'a'): r[tg] = tuple(REP['po'][f'{tg}_{i}'] for i in range(3))
                return r
            apm._learned_kernels_continental, apm._lk_pathop = lk_rep, po_rep
            import numpyro
            with numpyro.handlers.seed(rng_seed=0), numpyro.handlers.substitute(data=coords.constrain(jnp.asarray(np.asarray(xb_)[:nc]))):
                lk0 = o_lk({**small, **big}); po0 = o_po({**small, **big}, lk0)
            K0 = dict(lk={k: jnp.asarray(v) for k, v in lk0.items() if k in ('juv', 'juve', 'juv_real', 'juv_logb')},
                      po={f'{tg}_{i}': jnp.asarray(po0[tg][i]) for tg in ('j',) for i in range(3)})
            def potK(K):
                REP.clear(); REP['lk'] = K['lk']; REP['po'] = {**K['po'], **{f'a_{i}': po0['a'][i] for i in range(3)}}
                return potential_b(xb_, big)
            vK, gK = jax.jit(jax.value_and_grad(potK))(K0)
            print(json.dumps(dict(stage='nan_cot_value', value=float(vK), orig=float(v0))), flush=True)
            for grp in ('lk', 'po'):
                for k, g in gK[grp].items():
                    g = np.asarray(g); bad = ~np.isfinite(g)
                    loc = [list(map(int, ix)) for ix in np.argwhere(bad)[:8]]
                    print(json.dumps(dict(stage='nan_cot', name=f'{grp}.{k}', shape=list(g.shape), n_nonfinite=int(bad.sum()), first_bad_idx=loc,
                                          max_abs_finite=float(np.max(np.abs(g[~bad]))) if (~bad).any() else None)), flush=True)
            apm._learned_kernels_continental, apm._lk_pathop = o_lk, o_po
            return
        if os.environ.get('NL_KERN'):                   # kernel construction alone: forward vs reverse derivative per output
            import numpyro
            apm = next(m for m in list(sys.modules.values()) if m is not None and hasattr(m, '_learned_kernels_continental') and hasattr(m, '_lk_pathop'))
            cons = {k: np.asarray(v) for k, v in coords.constrain(jnp.asarray(np.asarray(xb_)[:nc])).items()}
            lkv = {k: jnp.asarray(cons[k]) for k in ('lk_q_juv', 'lk_shape_q_juv', 'lk_q_ad', 'lk_shape_q_ad') if k in cons}
            print(json.dumps(dict(stage='nan_kern_vals', vals={k: float(v) for k, v in lkv.items()}, module=apm.__name__)), flush=True)
            dat = {**small, **big}
            def outs(th):
                sub = dict(lkv); sub['lk_q_juv'] = th[0]; sub['lk_shape_q_juv'] = th[1]
                with numpyro.handlers.seed(rng_seed=0), numpyro.handlers.substitute(data=sub):
                    lkc = apm._learned_kernels_continental(dat)
                    po = apm._lk_pathop(dat, lkc)
                o = {f'lkc_{k}': v for k, v in lkc.items()}
                for tg in ('j', 'a'):
                    for nm, v in zip(('fP', 'D', 'share'), po[tg]): o[f'pathop_{tg}_{nm}'] = v
                return o
            th0 = jnp.asarray([lkv['lk_q_juv'], lkv['lk_shape_q_juv']], jnp.float64)
            o0 = outs(th0); rr = np.random.default_rng(3); rep = {}
            for k, v in o0.items():
                v = jnp.asarray(v)
                if v.size == 0: continue
                if jnp.iscomplexobj(v):
                    W = jnp.asarray(rr.standard_normal(v.shape) + 1j * rr.standard_normal(v.shape))
                    sc = lambda th, k=k, W=W: jnp.sum(jnp.real(jnp.conj(W) * outs(th)[k]))
                else:
                    W = jnp.asarray(rr.standard_normal(v.shape))
                    sc = lambda th, k=k, W=W: jnp.sum(W * outs(th)[k])
                gr = np.asarray(jax.jit(jax.grad(sc))(th0))
                fw = [float(jax.jit(lambda th, d: jax.jvp(sc, (th,), (d,))[1])(th0, jnp.asarray(e, jnp.float64))) for e in ([1., 0.], [0., 1.])]
                rep[k] = dict(shape=list(v.shape), val_finite=bool(np.all(np.isfinite(np.asarray(v)))), min_abs=float(np.min(np.abs(np.asarray(v)))),
                              rev=[float(g) for g in gr], fwd=fw)
                print(json.dumps(dict(stage='nan_kern_out', name=k, **rep[k])), flush=True)
            print(json.dumps(dict(stage='nan_kern_done', rev_nan=[k for k, r in rep.items() if not all(np.isfinite(r['rev']))])), flush=True)
            return
        if os.environ.get('NL_JVP'):                    # forward-mode derivative along each bad coordinate + a random direction
            fpot = jax.jit(lambda x, d: jax.jvp(lambda y: potential_b(y, big), (x,), (d,)))
            res = {}
            for j in [129, 131]:
                d = jnp.zeros(n).at[j].set(1.0); v_, dv = fpot(xb_, d); res[str(j)] = dict(fwd=float(dv), rev=float(g0[j]))
            rd = np.random.default_rng(1).standard_normal(n); v_, dv = fpot(xb_, jnp.asarray(rd))
            res['random'] = dict(fwd=float(dv), rev=float(np.dot(np.nan_to_num(g0, nan=0.0), rd)), rev_has_nan=bool(np.any(~np.isfinite(g0))))
            gn = jax.jit(jax.grad(lambda y: potential_b(y, big)))     # a second, separately compiled reverse pass (no value output)
            g2 = np.asarray(gn(xb_)); res['rev_grad_only_bad'] = [int(j) for j in np.flatnonzero(~np.isfinite(g2))][:20]
            print(json.dumps(dict(stage='nan_jvp', res=res)), flush=True)
            return
        jax.config.update('jax_debug_nans', True)
        try:
            vg(xb_, big); print(json.dumps(dict(stage='nan_debug', note='no NaN raised under debug_nans')), flush=True)
        except Exception as e:
            tb = traceback.format_exception(type(e), e, e.__traceback__)
            keep = [l for l in ''.join(tb).splitlines() if ('code_mv' in l or 'Error' in l or 'invalid' in l.lower() or l.startswith('    ')) and 'site-packages' not in l]
            print(json.dumps(dict(stage='nan_debug', err=repr(e)[:600], frames=keep[-60:])), flush=True)
        return
    if os.environ.get('NL_SCAN'):                       # 11-18 slice scan: set one constrained scalar site to target values (all else at
        site = os.environ['NL_SCAN']                    # the mode) and report every likelihood term's change from the mode
        targets = [float(v) for v in os.environ.get('NL_SCAN_VALUES', '.2,.3,.4').split(',')]
        x0n = np.asarray(x0, np.float64); cons = lambda xx: float(np.ravel(np.asarray(coords.constrain(jnp.asarray(xx[:nc]))[site]))[0])
        v0 = cons(x0n); js = []
        for j in range(nc):
            xx = x0n.copy(); xx[j] += 1e-3
            if abs(cons(xx) - v0) > 1e-9: js.append(j)
        assert len(js) == 1, (site, js)
        j = js[0]
        pterms = jax.jit(lambda xx: parts(xx, None, {**small, **big}))
        def terms(xx):
            out = pterms(jnp.asarray(xx)); d = {k: float(v) for k, v in out[1].items() if np.ndim(v) == 0}; d['_objective'] = float(out[0]); return d
        base = terms(x0n)
        print(json.dumps(dict(stage='scan_base', site=site, coord=j, value=v0, objective=base['_objective'], terms=base)), flush=True)
        GR = os.environ.get('NL_SCAN_GRAD') == '1'
        if GR:
            _v, _g = vg(jnp.asarray(x0n), big); _g = np.asarray(_g)
            print(json.dumps(dict(stage='scan_grad', at='base', value=float(_v), n_nonfinite=int((~np.isfinite(_g)).sum()), gnorm=float(np.linalg.norm(_g[np.isfinite(_g)])))), flush=True)
        for t in targets:
            lo, hi = x0n[j] - 15., x0n[j] + 15.
            inc = cons(np.r_[x0n[:j], hi, x0n[j + 1:]]) > cons(np.r_[x0n[:j], lo, x0n[j + 1:]])
            for _ in range(80):
                mid = .5 * (lo + hi); xx = x0n.copy(); xx[j] = mid
                if (cons(xx) < t) == inc: lo = mid
                else: hi = mid
            xx = x0n.copy(); xx[j] = .5 * (lo + hi); d = terms(xx)
            delta = {k: round(d[k] - base[k], 3) for k in d if k in base and abs(d[k] - base[k]) > 1e-3}
            print(json.dumps(dict(stage='scan', site=site, target=t, achieved=cons(xx), terms=d,
                                  delta=dict(sorted(delta.items(), key=lambda kv: -abs(kv[1]))))), flush=True)
            if GR:
                _v, _g = vg(jnp.asarray(xx), big); _g = np.asarray(_g)
                print(json.dumps(dict(stage='scan_grad', at=t, value=float(_v), n_nonfinite=int((~np.isfinite(_g)).sum()), gnorm=float(np.linalg.norm(_g[np.isfinite(_g)])))), flush=True)
        return
    if os.environ.get('NL_PARTS'):                      # SMC particles -> best_params.npz files (as laplace_fit_diag saves the mode)
        src = np.load(os.environ['NL_PARTS']); Xp = np.asarray(src['x'], np.float64); outd = Path(os.environ['NL_PARTS_OUT']); outd.mkdir(parents=True, exist_ok=True)
        ref = np.load(a.init); refd = {k: np.asarray(ref[k]) for k in ref.files}
        sizes = [('laplace_bbl', 12), ('laplace_cbc_counts', 5), ('laplace_natal', 2), ('laplace_specimens', 4)]
        assert n == nc + 1 + sum(s_ for _, s_ in sizes), (n, nc)
        def conv(x):
            v = {k: np.asarray(w) for k, w in coords.constrain(jnp.asarray(x[:nc])).items()}; o = dict(refd); o.update(v)
            o['laplace_route_sigma'] = np.asarray(np.exp(x[nc])); i0 = nc + 1
            for k, s_ in sizes: o[k] = np.asarray(x[i0:i0 + s_]); i0 += s_
            return o
        xm_ = np.asarray(np.load(os.environ['NL_PARTS_MASS'])['x0'], np.float64); om = conv(xm_)
        dif = {k: float(np.max(np.abs(np.asarray(om[k], np.float64) - np.asarray(refd[k], np.float64)))) for k in refd if k != 'observer_route_eps'}
        print(json.dumps(dict(stage='parts_mode_check', max_diff=max(dif.values()), worst=sorted(dif.items(), key=lambda t: -t[1])[:5])), flush=True)
        np.savez_compressed(outd / 'mode.npz', **om)
        sel = [int(v) for v in os.environ.get('NL_PARTS_IDX', ','.join(map(str, range(len(Xp))))).split(',')]
        for i in sel: np.savez_compressed(outd / f'p{i:03d}.npz', **conv(Xp[i]))
        print(json.dumps(dict(stage='parts_written', n=len(sel), out=str(outd))), flush=True)
        return
    if os.environ.get('NL_MAPALL'):                     # coordinate -> (site, element) map for the whole HMC vector
        xr = np.asarray(np.load(os.environ['NL_MAPALL'])['x0'], np.float64)
        base = {k: np.ravel(np.asarray(v)) for k, v in coords.constrain(jnp.asarray(xr[:nc])).items()}
        mp = {}
        for j in range(n):
            if j >= nc: mp[j] = ['extra', j - nc, None]; continue
            xx = xr.copy(); xx[j] += 1e-4; c2 = {k: np.ravel(np.asarray(v)) for k, v in coords.constrain(jnp.asarray(xx[:nc])).items()}
            hits = [(k, int(np.argmax(np.abs(c2[k] - base[k]))), float(base[k][int(np.argmax(np.abs(c2[k] - base[k])))])) for k in base if np.any(c2[k] != base[k])]
            mp[j] = list(hits[0]) if hits else ['none', -1, None]
        print(json.dumps(dict(stage='coord_map', n=n, nc=nc, map={str(k): v for k, v in mp.items()})), flush=True)
        return
    m = np.load(os.environ['TS_MASS'], allow_pickle=True); xm = np.asarray(m['x0'], np.float64); Lw = np.linalg.cholesky(np.asarray(m['Minv'], np.float64))
    X = np.concatenate([np.asarray(np.load(f)['x']).reshape(-1, n) for f in sorted(glob.glob(os.environ['TS_DRAWS']))])
    npts = min(int(os.environ.get('TS_NPTS', 10)), len(X)); idx = list(np.linspace(0, len(X) - 1, npts).astype(int))
    if os.environ.get('NL_CHECK'):                      # replay the typical study's exact trajectories for the listed draws
        draws = [int(v) for v in os.environ['NL_CHECK'].split(',')]; eps_l = [float(v) for v in os.environ.get('NL_EPS_LIST', '.02,.005,.002').split(',')]
        rng = np.random.default_rng(5); mom = {}
        for i in idx:
            rng.standard_normal(n); pp = rng.standard_normal(n)
            if i in draws: mom[i] = pp
        U0c = float(vg(jnp.asarray(xm), big)[0])
        def UGc(u):
            v, g = vg(jnp.asarray(xm + Lw @ u), big); return float(v) - U0c, Lw.T @ np.asarray(g, np.float64)
        for i in draws:
            for e in eps_l:
                nst = int(round(1.0 / e)); u = np.linalg.solve(Lw, X[i] - xm); Uq, g = UGc(u); H0 = Uq + .5 * mom[i] @ mom[i]; p = mom[i] - .5 * e * g
                mx, bad, first = 0.0, None, None
                for k in range(nst):
                    u = u + e * p; Uq, g = UGc(u)
                    if not (np.isfinite(Uq) and np.all(np.isfinite(g))):
                        bad = dict(step=k + 1, value_finite=bool(np.isfinite(Uq)), n_bad_grad=int((~np.isfinite(g)).sum())); break
                    pf = p - .5 * e * g; dH = Uq + .5 * pf @ pf - H0; mx = max(mx, abs(dH))
                    if first is None and abs(dH) > 1000: first = dict(step=k + 1, dH=round(dH, 1))
                    p = p - e * g
                print(json.dumps(dict(stage='nan_check', draw=i, eps=e, steps=nst, nonfinite=bad, max_abs_dH=round(mx, 4), first_div=first)), flush=True)
        return
    target = int(os.environ.get('NL_DRAW', 8)); rng = np.random.default_rng(5); p0 = None
    for i in idx:                                       # replay the study's RNG sequence up to the target point
        rng.standard_normal(n)                          # Lanczos start vector
        p = rng.standard_normal(n)                      # momentum
        if i == target: p0 = p; break
    assert p0 is not None, f'draw {target} not among the study points {idx}'
    eps = float(os.environ.get('NL_EPS', .002)); U0 = float(vg(jnp.asarray(xm), big)[0])
    def UG(u):
        v, g = vg(jnp.asarray(xm + Lw @ u), big); return float(v), Lw.T @ np.asarray(g, np.float64)
    u = np.linalg.solve(Lw, X[target] - xm); U, g = UG(u); p = p0 - .5 * eps * g; ulast = u.copy(); kbad = None
    for k in range(2000):
        unew = u + eps * p; Un, gn = UG(unew)
        if not (np.isfinite(Un) and np.all(np.isfinite(gn))):
            kbad = k + 1; break
        ulast, u, g = u, unew, gn; p = p - eps * g
    print(json.dumps(dict(stage='nan_trajectory', draw=target, eps=eps, first_nonfinite_step=kbad, value_finite_at_bad=bool(np.isfinite(Un)),
                          grad_finite_at_bad=bool(np.all(np.isfinite(gn))))), flush=True)
    if kbad is None:
        print(json.dumps(dict(stage='nan_none', note='no non-finite value within 2000 steps')), flush=True); return
    lo, hi = u, unew                                    # bisect: lo finite, hi not
    def finite(uu):
        v, gg = vg(jnp.asarray(xm + Lw @ uu), big); return bool(np.isfinite(float(v)) and np.all(np.isfinite(np.asarray(gg))))
    for _ in range(40):
        mid = .5 * (lo + hi)
        lo, hi = (mid, hi) if finite(mid) else (lo, mid)
    def report(uu, tag):
        x = jnp.asarray(xm + Lw @ uu); out, lj, lsg, pp = pieces(x, big)
        terms = {k: float(np.asarray(v)) for k, v in out[1].items() if np.asarray(v).size == 1} if isinstance(out[1], dict) else {}
        v, gg = vg(x, big); gg = np.asarray(gg)
        bad_grad = [int(j) for j in np.flatnonzero(~np.isfinite(gg))][:20]
        return dict(tag=tag, potential=float(v), objective=float(np.asarray(out[0])), log_jacobian=float(lj), log_sigma=float(lsg), tail_prior=float(pp),
                    nonfinite_terms=[k for k, t in terms.items() if not np.isfinite(t)], terms=terms, n_nonfinite_grad=int((~np.isfinite(gg)).sum()),
                    nonfinite_grad_coords=bad_grad)
    rlo, rhi = report(lo, 'last_finite'), report(hi, 'first_nonfinite')
    print(json.dumps(dict(stage='nan_terms', last_finite=rlo, first_nonfinite=rhi), default=str), flush=True)   # terms first, in case constrain() fails
    np.savez(Path(a.out) / 'nan_points.npz', lo=xm + Lw @ lo, hi=xm + Lw @ hi, draw=X[target])
    bad = [int(j) for j in rhi['nonfinite_grad_coords']]
    if bad:                                              # which site owns each bad coordinate; which term's gradient is non-finite there
        xb_ = xm + Lw @ hi; base = {k: np.asarray(v) for k, v in coords.constrain(jnp.asarray(xb_[:nc])).items()}
        own = {}
        for j in bad:
            if j >= nc: own[j] = 'hmc_extra_%d' % (j - nc); continue
            xx = xb_.copy(); xx[j] += 1e-4; c2 = {k: np.asarray(v) for k, v in coords.constrain(jnp.asarray(xx[:nc])).items()}
            own[j] = []
            for k in base:
                d = np.abs(np.ravel(c2[k]) - np.ravel(base[k]))
                if np.any(d > 0): e = int(np.argmax(d)); own[j].append((k, e, float(np.ravel(base[k])[e])))
        print(json.dumps(dict(stage='nan_coord_sites', owners={str(k): v for k, v in own.items()}), default=str), flush=True)
        if os.environ.get('NL_SITES'):                   # per numpyro site: which log_prob has a non-finite gradient (value finite)
            cell = dict(zip(parts.__code__.co_freevars, parts.__closure__))['log_density']; orig = cell.cell_contents; ST = []
            def ld(model, args_, kwargs_, params):
                lp_, tr = orig(model, args_, kwargs_, params); names_, vals = [], []
                for nm, site in tr.items():
                    if site['type'] != 'sample': continue
                    inter = site.get('intermediates') or []
                    lpv = site['fn'].log_prob(site['value'], *inter) if inter else site['fn'].log_prob(site['value'])
                    if site.get('scale') is not None: lpv = lpv * site['scale']
                    names_.append(nm); vals.append(jnp.sum(lpv))
                ST.append((names_, jnp.stack(vals), lp_)); return lp_, tr
            cell.cell_contents = ld
            def sitevec(x):
                ST.clear(); o0 = parts(x, None, {**small, **big})[0]; nm_, sv, lp_ = ST[0]; SN[:] = nm_
                return jnp.concatenate([sv, jnp.stack([lp_, o0])])
            SN = []
            Js = _rows_seq(jax, jnp, sitevec, jnp.asarray(xb_), bad); cell.cell_contents = orig
            labs = SN + ['lp_total', 'objective']
            rows_s = {kk: [float(v) for v in Js[i]] for i, kk in enumerate(labs)}
            print(json.dumps(dict(stage='nan_site_grads', coords=bad, nonfinite={k: v for k, v in rows_s.items() if not all(np.isfinite(v))},
                                  n_sites=len(SN))), flush=True)
            return
        keys = [k for k in rhi['terms']]
        def termvec(x):
            o = parts(x, None, {**small, **big})[1]
            return jnp.stack([jnp.asarray(o[k], jnp.float64).reshape(()) for k in keys] + [coords.log_jacobian(x[:nc])])
        J = _rows_seq(jax, jnp, termvec, jnp.asarray(xb_), bad)
        rows = {kk: [float(v) for v in J[i]] for i, kk in enumerate(keys + ['log_jacobian'])}
        print(json.dumps(dict(stage='nan_term_grads', coords=bad, nonfinite={k: v for k, v in rows.items() if not all(np.isfinite(v))},
                              finite_nonzero={k: v for k, v in rows.items() if all(np.isfinite(v)) and any(v)})), flush=True)
    xd, xb = X[target], xm + Lw @ hi; du = np.abs(np.linalg.solve(Lw, xb - xd))
    top_raw = [dict(coord=int(j), at_draw=float(xd[j]), at_bad=float(xb[j])) for j in np.argsort(-np.abs(xb - xd))[:15]]
    moved = []
    try:
        con = lambda xx: {k: np.asarray(v) for k, v in coords.constrain(jnp.asarray(xx[:nc])).items()}
        c0, c1 = con(xd), con(xb)
        for k in c0:
            d = np.abs(np.ravel(c1[k]) - np.ravel(c0[k])); s = np.abs(np.ravel(c0[k])) + 1e-6
            j = int(np.argmax(d / s)); moved.append((k, float((d / s)[j]), float(np.ravel(c0[k])[j]), float(np.ravel(c1[k])[j]), j))
        moved.sort(key=lambda t: -t[1])
    except Exception as e:
        print(json.dumps(dict(stage='nan_constrain_failed', err=repr(e)[:300], coords_attrs=[a_ for a_ in dir(coords) if not a_.startswith('_')])), flush=True)
    print(json.dumps(dict(stage='nan_raw_moved', top_raw_coords=top_raw, top_whitened_moves=[int(j) for j in np.argsort(-du)[:10]])), flush=True)
    print(json.dumps(dict(stage='nan_report', dist_u=float(np.linalg.norm(hi - np.linalg.solve(Lw, X[target] - xm))), last_finite=rlo, first_nonfinite=rhi,
                          sigma_lo_hi=[float(np.exp((xm + Lw @ lo)[nc])), float(np.exp((xm + Lw @ hi)[nc]))],
                          most_moved_constrained=[dict(site=k, rel_change=round(r, 4), at_draw=a_, at_bad=b_, elem=j) for k, r, a_, b_, j in moved[:15]]),
                     default=str), flush=True)


L.run_hmc = run_nan
if __name__ == '__main__':
    sys.argv = ['laplace_fit_diag.py'] + sys.argv[1:]
    L.main()
