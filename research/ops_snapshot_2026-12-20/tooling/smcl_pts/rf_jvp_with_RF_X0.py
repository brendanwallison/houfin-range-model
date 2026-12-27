"""REFITFIX harness (12-02): full fit objective (laplace_fit_diag parts()[0], the SMC runner's data / arguments) at P_RO1_LEFF,
one variant per process (variant = the HOUFIN_* env switches). Stages (env RF_STAGES, comma list):
  terms  : per-term values, objective value + value_and_grad (finite, norm), compile + run times, memory_analysis temp sizes,
           host RSS;
  fields : unit checks on the model trace (zero piece Q_0 = Sj, Qa_0 = Sa; shapes) and Na/Nj grids saved for cross-variant
           identities;
  hess   : forward-over-forward Hessian columns of the BBL m-array term (and the total) along movement coordinates.
Output: $RF_OUT/rf_<TAG>.json (+ fields_<TAG>.npz, grad_<TAG>.npy)."""
import json, os, sys, time, resource
from pathlib import Path
import numpy as np
SP = Path('/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad')
sys.path.insert(0, os.environ.get('RF_PRECOND', str(SP / 'precond')))
import laplace_fit_diag as L
import laplace_fit_smc_pws9 as P9
OUT = Path(os.environ.get('RF_OUT', '/mnt/e/Datasets/houfin/grid54/sandbox/REFITFIX')); OUT.mkdir(parents=True, exist_ok=True)
STAGES = os.environ.get('RF_STAGES', 'terms').split(','); TAG = os.environ.get('TAG', 'x'); NREP = int(os.environ.get('NREP', '2'))
MV = ['native_leave_juv', 'native_leave_ad', 'else_leave_juv', 'else_leave_ad', 'lk_q_juv', 'lk_q_ad', 'lk_shape_q_juv', 'lk_shape_q_ad']
SW = ['HOUFIN_SETTLE_PERPIECE', 'HOUFIN_SETTLE_OFF', 'HOUFIN_SETTLE_PP_AGES', 'HOUFIN_SETTLE_PP_MASK', 'HOUFIN_PATH_FINE',
      'HOUFIN_PATH_FINE_EDGES', 'HOUFIN_OOR_HINGE', 'HOUFIN_OOR_TAU', 'HOUFIN_BBL_SAFELOG', 'HOUFIN_SMOOTH_KINKS', 'HOUFIN_AJ_MEMB_SAFE']


def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
def log(**k): print(json.dumps(dict(t=time.strftime('%H:%M:%S'), rss_gb=rss(), **k), default=float), flush=True)


def diag(a, parts, coords, x0, jax, jnp, info, sig_cfg, t0):
    R = dict(tag=TAG, env={k: os.environ.get(k) for k in SW}, stages=STAGES)
    rpath = OUT / f'rf_{TAG}.json'
    if rpath.exists():
        R.update({k: v for k, v in json.loads(rpath.read_text()).items() if k not in ('env', 'stages')})
    def save(): rpath.write_text(json.dumps(R, indent=1, default=float))
    labs, ok = P9.element_labels(coords, parts, a, np.asarray(x0).size); assert ok
    li = {l: i for i, l in enumerate(labs)}; MV.extend([k for k in ("natk_dlog_common", "natk_dlog_juv", "natk_dlog_ad", "natk_shape_z_juv", "natk_shape_z_ad", "intro_mix_tmid_z", "intro_mix_tau_z", "intro_mix_end_z") if k in li and k not in MV]); MV[:] = [k for k in MV if k in li]; imv = np.array([li[k] for k in MV])
    (OUT / f'labs_{TAG}.json').write_text(json.dumps(list(labs)))
    if os.environ.get('RF_X0'):   # 12-27 (default off): evaluate at sampler particle ROW of an smc_state/smc_final npz ('path:row'); same coordinate layout required
        _p, _r = os.environ['RF_X0'].rsplit(':', 1); _xp = np.load(_p)['x'][int(_r)]
        if _xp.size != np.asarray(x0).size: raise SystemExit(f'RF_X0 size {_xp.size} != readout x0 size {np.asarray(x0).size}')
        log(stage='x0_override', src=_p, row=int(_r), max_abs_diff_vs_init=float(np.abs(_xp - np.asarray(x0)).max())); x0 = _xp
    x0 = jnp.asarray(np.asarray(x0, np.float64))
    fv = dict(zip(parts.__code__.co_freevars, parts.__closure__))
    cell = fv['log_density']; orig = cell.cell_contents; hold = {}
    def ld(*aa, **kw):
        lp, tr = orig(*aa, **kw); hold['tr'] = tr; return lp, tr
    cell.cell_contents = ld
    arrays = fv['arrays'].cell_contents
    big = {k: jax.device_put(v) for k, v in arrays.items() if getattr(v, 'nbytes', 0) >= 2 ** 20}
    small = {k: v for k, v in arrays.items() if k not in big}

    def site_lp(s):
        v = s['fn'].log_prob(s['value'])
        if s.get('scale') is not None: v = v * s['scale']
        if s.get('mask') is not None: v = jnp.where(s['mask'], v, 0.)
        return jnp.sum(v)

    def terms(x, bg):
        obj, d = parts(x, None, {**small, **bg})[:2]
        tr = hold.pop('tr'); T = {}
        pri, nest, oth = 0., 0., 0.
        for nm, s in tr.items():
            if s['type'] != 'sample' or nm == 'obs': continue
            v = site_lp(s)
            if nm.startswith('nest_loglik'): nest = nest - v
            elif s.get('is_observed') and 'prior' not in nm and type(s['fn']).__name__ != 'Unit': oth = oth - v
            else: pri = pri - v
        T['prior'] = pri; T['nestwatch'] = nest; T['other_obs'] = oth
        T['bbs'] = d['marginal_obs']; T['cbc_early'] = d['cbc_count_nll']; T['specimens'] = d['specimen_nll']
        T['range_absence'] = d['absence_cost']; T['range_presence'] = d['range_presence_cost']; T['presence'] = d['presence_cost']
        T['oor'] = d['oor_cost']; T['bbl_marray'] = d['bbl_nll']; T['natal_juv'] = -d['natal_juv_ll']; T['natal_adult'] = -d['natal_adult_ll']
        T['natal_other'] = d['natal_cost'] - T['natal_juv'] - T['natal_adult']
        T['total'] = obj
        T['residual'] = obj - sum(v for k, v in T.items() if k != 'total')
        return T

    if 'terms' in STAGES:
        tj = jax.jit(terms)
        ts = time.time(); T0 = {k: float(v) for k, v in tj(x0, big).items()}; hold.clear()
        R['T'] = T0; R['terms_first_s'] = time.time() - ts; log(stage='terms', **T0); save()
        fo = jax.jit(lambda x, bg: parts(x, None, {**small, **bg})[0])
        ts = time.time(); co = fo.lower(x0, big).compile(); R['obj_compile_s'] = time.time() - ts; hold.clear()
        R['obj_temp_gb'] = co.memory_analysis().temp_size_in_bytes / 1e9
        f = co(x0, big); jax.block_until_ready(f); hold.clear(); tt = []
        for i in range(NREP):
            ts = time.time(); f = co(x0, big); jax.block_until_ready(f); hold.clear(); tt.append(time.time() - ts)
        R['obj_s'] = tt; R['f'] = float(f); log(stage='obj', f=float(f), s=tt, temp=R['obj_temp_gb']); save()
        fb = jax.jit(jax.value_and_grad(lambda x, bg: parts(x, None, {**small, **bg})[0]))
        ts = time.time(); cb = fb.lower(x0, big).compile(); R['vg_compile_s'] = time.time() - ts; hold.clear()
        if os.environ.get("RF_HLO"): open(os.environ["RF_HLO"], "w").write(cb.as_text()); log(stage="hlo_written", path=os.environ["RF_HLO"])
        ma = cb.memory_analysis(); R['vg_temp_gb'] = ma.temp_size_in_bytes / 1e9
        v = cb(x0, big); jax.block_until_ready(v); hold.clear(); tt = []
        for i in range(NREP):
            ts = time.time(); v = cb(x0, big); jax.block_until_ready(v); hold.clear(); tt.append(time.time() - ts)
        g = np.asarray(v[1]); np.save(OUT / f'grad_{TAG}.npy', g)
        R.update(vg_s=tt, f_vg=float(v[0]), gnorm=float(np.linalg.norm(g)), gfinite=bool(np.all(np.isfinite(g))),
                 n_nonfinite=int(np.sum(~np.isfinite(g))), gmax=float(np.max(np.abs(g))), gmax_at=labs[int(np.argmax(np.abs(g)))],
                 grad_mv=dict(zip(MV, g[imv].tolist())), rss_peak_gb=rss())
        log(stage='vg', **{k: R[k] for k in ('f_vg', 'gnorm', 'gfinite', 'vg_s', 'vg_temp_gb', 'gmax_at')}); save()

    if 'jvp' in STAGES:   # fixattr 12-14: per-term directional derivatives along the survival / fecundity intercepts
        JN = [n for n in os.environ.get('RF_JVP_NAMES', 'alpha_a,alpha_j,alpha_f,alpha_k').split(',') if n in li]; R['jvp_missing'] = [n for n in os.environ.get('RF_JVP_NAMES', '').split(',') if n and n not in li]
        R['jvp_labels_found'] = JN
        jt = jax.jit(lambda x, bg, v: jax.jvp(lambda xx: terms(xx, bg), (x,), (v,)))
        out = R.get('jvp', {})
        for n in JN:
            ts = time.time(); v = jnp.zeros_like(x0).at[li[n]].set(1.)
            _p, _t = jt(x0, big, v); hold.clear(); R['T_jvp'] = {k: float(val) for k, val in _p.items()}; out[n] = {k: float(val) for k, val in _t.items()}
            out[n]['_s'] = time.time() - ts; out[n]['_x0'] = float(x0[li[n]])
            R['jvp'] = out; log(stage='jvp', name=n, **out[n]); save()

    if 'fd' in STAGES:   # 12-15 intromix_learn: central finite differences of every term along labelled coordinates + rho readout
        FN = [n for n in os.environ.get('RF_FD_NAMES', '').split(',') if n in li]; HS = [float(h) for h in os.environ.get('RF_FD_H', '0.05').split(',')]
        R['fd_missing'] = [n for n in os.environ.get('RF_FD_NAMES', '').split(',') if n and n not in li]
        tj2 = jax.jit(terms)
        def rho_of(x, bg):
            parts(x, None, {**small, **bg}); tr = hold.pop('tr')
            return {k: tr[k]['value'] for k in ('intro_mix_rho', 'intro_mix_tmid', 'intro_mix_tau', 'intro_mix_tmid_z', 'intro_mix_tau_z', 'intro_mix_t50', 'intro_mix_tmid_int', 'intro_mix_end_z', 'intro_mix_end') if k in tr}
        rj = jax.jit(rho_of)
        R['rho'] = {'x0': {k: np.asarray(v).tolist() for k, v in rj(x0, big).items()}}; hold.clear(); save()
        for n in FN:   # RF_RHO_STEPS: readouts at x0 + v along each FD coordinate
            for v in [float(u) for u in os.environ.get('RF_RHO_STEPS', '').split(',') if u]:
                R['rho'][f'{n}{v:+g}'] = {k: np.asarray(vv).tolist() for k, vv in rj(x0.at[li[n]].add(v), big).items()}; hold.clear()
            save()
        if len(FN) == 2:   # corners (+-1, +-1) of the two FD coordinates
            import itertools
            for sg in itertools.product((-1., 1.), repeat=2):
                R['rho'][f'corner{sg[0]:+.0f}{sg[1]:+.0f}'] = {k: np.asarray(v).tolist() for k, v in rj(x0.at[li[FN[0]]].add(sg[0]).at[li[FN[1]]].add(sg[1]), big).items()}; hold.clear()
            save()
        out = R.get('fd', {})
        for n in FN:
            R['rho'][n + '+1'] = {k: np.asarray(v).tolist() for k, v in rj(x0.at[li[n]].add(1.), big).items()}; hold.clear()
            for h in HS:
                ts = time.time()
                Tp = {k: float(v) for k, v in tj2(x0.at[li[n]].add(h), big).items()}; hold.clear()
                Tm = {k: float(v) for k, v in tj2(x0.at[li[n]].add(-h), big).items()}; hold.clear()
                out[f'{n}@{h}'] = {k: (Tp[k] - Tm[k]) / (2 * h) for k in Tp}
                R['fd'] = out; log(stage='fd', name=n, h=h, total=out[f'{n}@{h}']['total'], s=time.time() - ts); save()

    if 'fit' in STAGES:   # 12-15 local refit preview: L-BFGS-B on the full objective (the fit's own options), all free sites free
        from scipy.optimize import minimize
        NIT = int(os.environ.get('RF_FIT_ITERS', '200')); FDIR = OUT / f'fit_{TAG}'; FDIR.mkdir(exist_ok=True)
        RD = [k for k in os.environ.get('RF_FIT_READ', 'intro_mix_end,intro_mix_tmid,intro_mix_tau,native_leave_juv,native_leave_ad,'
              'native_else_leave_juv,native_else_leave_ad,native_leave_pop_ad,adult_res_rho,alpha_a,alpha_j,alpha_f,alpha_k,'
              'lk_mean_km_juv,lk_mean_km_ad,natk_mean_km_juv,natk_mean_km_ad,allee_n50,founders_scale,natk_shape_z_juv,natk_shape_z_ad').split(',') if k]
        def tread(x, bg):   # terms + cheap scalar readouts from the same trace
            obj, d = parts(x, None, {**small, **bg})[:2]; tr = hold['tr']
            return {k: tr[k]['value'] for k in RD if k in tr and getattr(tr[k]['value'], 'size', 2) == 1}
        tjf = jax.jit(terms); rjf = jax.jit(tread)
        fvg = jax.jit(jax.value_and_grad(lambda x, bg: parts(x, None, {**small, **bg})[0]))
        nc = int(np.asarray(coords.x0).size)
        def ckpt(x, tag):   # best_params in the fit's own layout (laplace_fit_diag save()), + raw x / labels
            x = np.asarray(x, np.float64); d, e = info(jnp.asarray(x)); hold.clear(); sg = float(d['sigma'])
            vals = {k: np.asarray(v) for k, v in coords.constrain(jnp.asarray(x[:nc])).items()}
            vals['observer_route_eps'] = (np.asarray(e) * sg + float(d['route_mean'])) / sig_cfg
            vals['laplace_route_mean'] = np.asarray(float(d['route_mean'])); vals['laplace_route_sigma'] = np.asarray(sg)
            tail = {'bbl_report[': 'laplace_bbl', 'cbc_counts[': 'laplace_cbc_counts', 'natal.': 'laplace_natal', 'specimens.': 'laplace_specimens',
                    'year_wiggle[': 'laplace_year_wiggle_x', 'route_skew': 'laplace_route_skew'}
            for pre, key in tail.items():
                ix = [i for i, l in enumerate(labs) if l.startswith(pre)]
                if ix: vals[key] = x[ix]
            if any(l.startswith('cbc_rate.') for l in labs):
                vals['laplace_route_cbc_rate'] = np.asarray([float(d['cbc_s']), float(d['cbc_p']), float(d['cbc_logphi'])])
            tmp = FDIR / 'best_params.tmp.npz'; np.savez_compressed(tmp, **vals); tmp.replace(FDIR / 'best_params.npz')
            np.savez_compressed(FDIR / 'fit_x.npz', x=x, labels=np.asarray(labs), tag=tag)
        best = dict(f=np.inf, x=np.asarray(x0, np.float64)); cnt = dict(it=0, f=0); tf = (FDIR / 'trace.jsonl').open('a'); tfit = time.time()
        def fun(x):
            v, g = fvg(jnp.asarray(x), big); hold.clear(); v, g = float(v), np.asarray(g, np.float64); cnt['f'] += 1
            if not (np.isfinite(v) and np.isfinite(g).all()): return np.inf, np.zeros_like(x)
            if v < best['f']: best.update(f=v, x=np.array(x), gmax=float(np.abs(g).max()))
            return v, g
        REVERY = int(os.environ.get('RF_FIT_READ_EVERY', '5'))   # full terms + readouts every REVERY iterations (~36 s each)
        _ie = li.get('intro_mix_end_z')
        _xl, _xs = float(os.environ.get('HOUFIN_INTRO_MIX_XLOC', '1992')), float(os.environ.get('HOUFIN_INTRO_MIX_XSD', '2'))
        def cb(xk, *aa):
            cnt['it'] += 1
            xe = None if _ie is None else _xl + _xs * float(best['x'][_ie])   # free from the optimiser state (z coordinate, prior loc 0 / scale 1)
            if cnt['it'] % REVERY and cnt['it'] != NIT:
                row = dict(iteration=cnt['it'], sec=round(time.time() - tfit, 1), f_evals=cnt['f'], total=best['f'], x_end=xe, grad_max=best.get('gmax'))
                tf.write(json.dumps(row) + '\n'); tf.flush(); log(stage='fit_it', iteration=cnt['it'], total=best['f'], sec=row['sec'], x_end=xe)
                if cnt['it'] % 10 == 0: ckpt(best['x'], f"it{cnt['it']}")
                return
            T = {k: float(v) for k, v in tjf(jnp.asarray(best['x']), big).items()}; hold.clear()
            rd = {k: float(np.asarray(v).ravel()[0]) for k, v in rjf(jnp.asarray(best['x']), big).items()}; hold.clear()
            row = dict(iteration=cnt['it'], sec=round(time.time() - tfit, 1), f_evals=cnt['f'], total=T['total'], prior=T['prior'],
                       data=T['total'] - T['prior'], x_end=xe, grad_max=best.get('gmax'), terms=T, read=rd)
            tf.write(json.dumps(row) + '\n'); tf.flush(); log(stage='fit_it', iteration=cnt['it'], total=T['total'], sec=row['sec'],
                                                         x_end=rd.get('intro_mix_end'))
            if cnt['it'] % 10 == 0: ckpt(best['x'], f"it{cnt['it']}")
        f0, _ = fun(np.asarray(x0, np.float64)); log(stage='fit_start', f0=f0, n=int(np.asarray(x0).size), iters=NIT)
        res = minimize(fun, np.asarray(x0, np.float64), jac=True, method='L-BFGS-B', callback=cb,
                       options=dict(maxiter=NIT, maxcor=200, maxls=40, ftol=1e-12, gtol=1e-4))
        ckpt(best['x'], 'final'); R['fit'] = dict(iters=cnt['it'], f_evals=cnt['f'], f0=f0, f_best=best['f'], message=str(res.message),
                                                  sec=time.time() - tfit, sec_per_it=(time.time() - tfit) / max(cnt['it'], 1)); save()
        log(stage='fit_done', **R['fit'])

    if 'fields' in STAGES:
        def fld(x, bg):
            parts(x, None, {**small, **bg}); tr = hold.pop('tr')
            return {k: tr[k]['value'] for k in ('Q_flat', 'Qa_flat', 'Sj_flat', 'Sa_flat', 'Na_grid', 'Nj_grid', 'lk_juv_real', 'lk_ad_real')
                    if k in tr}
        F = {k: np.asarray(v) for k, v in jax.jit(fld)(x0, big).items()}; hold.clear()
        T_, = F['Sj_flat'].shape[:1]
        Q = F['Q_flat'].reshape(T_, -1, F['Q_flat'].shape[-1]); Qa = F['Qa_flat'].reshape(T_, -1, F['Qa_flat'].shape[-1])
        Sj = F['Sj_flat'].reshape(T_, -1); Sa = F['Sa_flat'].reshape(T_, -1)
        R['fields'] = dict(K=int(Q.shape[-1]), juv_piece_mass=np.round(F['lk_juv_real'].sum((1, 2)), 5).tolist(),
                           q0_minus_sj_max=float(np.abs(Q[..., 0] - Sj).max()), qa0_minus_sa_max=float(np.abs(Qa[..., 0] - Sa).max()),
                           q_over_sj_piece_mean=np.round((Q / np.maximum(Sj, 1e-12)[..., None]).mean((0, 1)), 4).tolist(),
                           qa_over_sa_piece_mean=np.round((Qa / np.maximum(Sa, 1e-12)[..., None]).mean((0, 1)), 4).tolist(),
                           breeders_total_by_decade={str(1902 + 10 * i): float(F['Na_grid'][10 * i:10 * i + 10].sum((1, 2)).mean())
                                                     for i in range(13)})
        np.savez_compressed(OUT / f'fields_{TAG}.npz', Na=F['Na_grid'], Nj=F['Nj_grid'])
        log(stage='fields', **R['fields']); save()

    if 'vital' in STAGES:   # 12-15: per cell-year vital rates at the init params (forward only)
        def vit(x, bg):
            parts(x, None, {**small, **bg}); tr = hold.pop('tr')
            return {k: tr[k]['value'] for k in ('Sa_flat', 'Sj_flat', 'Fmax_flat', 'K_flat', 'Na_grid') if k in tr}
        F = {k: np.asarray(v, np.float32) for k, v in jax.jit(vit)(x0, big).items()}; hold.clear()
        np.savez_compressed(OUT / f'vital_{TAG}.npz', **F)
        log(stage='vital', shapes={k: list(v.shape) for k, v in F.items()}); save()

    if 'dumpdis' in STAGES:   # 12-18: disease-modifier inputs (severity basis, native shape, onset) for the regional severity readout
        D_ = {k: np.asarray(v) for k, v in arrays.items() if any(s in k.lower() for s in ('sev', 'native_shape', 'onset', 'lag_basis'))}
        np.savez_compressed(OUT / f'dis_inputs_{TAG}.npz', **D_); log(stage='dumpdis', keys={k: list(v.shape) for k, v in D_.items()}); save()

    if 'ro' in STAGES:   # 12-16 standard per-segment readout: rate fields, breeders, mated fraction (model's own Allee form), all small trace values
        from src.model import age_forward as _af
        def rof(x, bg):
            obj, d = parts(x, None, {**small, **bg})[:2]; tr = hold.pop('tr')
            big_ = {k: tr[k]['value'] for k in ('Sa_flat', 'Sj_flat', 'Fmax_flat', 'K_flat', 'Na_grid', 'Nj_grid') if k in tr}
            sc = {k: v['value'] for k, v in tr.items() if v.get('type') in ('sample', 'deterministic') and k != 'obs'
                  and getattr(v['value'], 'size', 99) <= 8}
            return obj, big_, sc
        obj, F, SC = jax.jit(rof)(x0, big); hold.clear()
        F = {k: np.asarray(v) for k, v in F.items()}; SC = {k: np.asarray(v, np.float64) for k, v in SC.items()}
        g = float(np.ravel(SC['allee_gamma'])[0])
        if 'allee_k' in SC: _af.ALLEE_AGG_K = float(np.ravel(SC['allee_k'])[0])   # 12-20 learnable k: use the fitted value, not the traced global
        mated = np.asarray(_af.allee_mated_fraction(jnp.asarray(g * F['Na_grid']))).astype(np.float16)
        np.savez_compressed(OUT / f'ro_{TAG}.npz', objective=float(obj), mated=mated,
                            **{k: v.astype(np.float32) for k, v in F.items()}, **{'s__' + k: v for k, v in SC.items()})
        log(stage='ro', objective=float(obj), n_scalars=len(SC), allee_gamma=g); save()

    if 'hess' in STAGES:
        cols = [c for c in os.environ.get('RF_HCOLS', 'lk_q_ad,native_leave_juv').split(',')]
        def tb(xm, bg):
            T = terms(x0.at[imv].set(xm), bg); return jnp.stack([T['bbl_marray'], T['total']])
        if os.environ.get('RF_HESS_FULL', '0') == '1':   # full column: jacfwd (8 tangents) inside a jvp (~79 GB host)
            Jf = jax.jacfwd(tb)
            Hc = jax.jit(lambda xm, bg, e: jax.jvp(lambda z: Jf(z, bg), (xm,), (e,))[1])
        else:   # diagonal entry only: forward-over-forward second directional derivative along e (one tangent pair)
            def _d1(z, bg, e): return jax.jvp(lambda u: tb(u, bg), (z,), (e,))[1]
            Hc = jax.jit(lambda xm, bg, e: jnp.outer(jax.jvp(lambda z: _d1(z, bg, e), (xm,), (e,))[1], e))   # (2, 8), only entry i set
        R['hess_mode'] = 'full_column' if os.environ.get('RF_HESS_FULL', '0') == '1' else 'diagonal_only'
        H = {}
        for c in cols:
            i = MV.index(c); ts = time.time()
            h = np.asarray(Hc(x0[imv], big, jnp.zeros(len(MV)).at[i].set(1.))); hold.clear()
            H[c] = dict(bbl=h[0].tolist(), total=h[1].tolist(), bbl_nonfinite=int(np.sum(~np.isfinite(h[0]))),
                        total_nonfinite=int(np.sum(~np.isfinite(h[1]))), sec=time.time() - ts)
            log(stage='hcol', col=c, bbl_nonfinite=H[c]['bbl_nonfinite'], total_nonfinite=H[c]['total_nonfinite'],
                bbl_diag=h[0][i], total_diag=h[1][i], sec=H[c]['sec'])
            R['hess'] = H; save()
    R['hours'] = (time.time() - t0) / 3600; save(); log(stage='done', hours=R['hours'])


L.run_hmc = diag
if __name__ == '__main__':
    sys.argv = ['laplace_fit_diag.py'] + sys.argv[1:]
    L.main()
