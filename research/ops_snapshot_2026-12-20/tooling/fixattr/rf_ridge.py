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
    li = {l: i for i, l in enumerate(labs)}; MV.extend([k for k in ("natk_dlog_common", "natk_dlog_juv", "natk_dlog_ad", "natk_shape_z_juv", "natk_shape_z_ad") if k in li and k not in MV]); MV[:] = [k for k in MV if k in li]; imv = np.array([li[k] for k in MV])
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
    if 'dumpx' in STAGES:   # 12-15: harness coordinates of RF_INIT (for interpolation between optima)
        (OUT / f'x_{TAG}.json').write_text(json.dumps(dict(labs=list(labs), x0=np.asarray(x0).tolist()))); log(stage='dumpx', n=len(labs))
    if 'interp' in STAGES:   # 12-15: score a list of x vectors (RF_INTERP npz: X (k,n), names (k,)) with one compiled terms()
        if os.environ.get('RF_SWEEP'):   # 'label:v1,v2,...' -> x0 with that coordinate set to each value
            _lab, _vals = os.environ['RF_SWEEP'].split(':'); _i = li[_lab]; _vals = [float(v) for v in _vals.split(',')]
            X = np.array([np.asarray(x0).copy() for _ in _vals]); nmz = []
            for j, v in enumerate(_vals): X[j, _i] = v; nmz.append(f'{_lab}={v:+.4f}')
        else:
            Z = np.load(os.environ['RF_INTERP'], allow_pickle=True); X = np.asarray(Z['X']); nmz = [str(n) for n in Z['names']]
        assert X.shape[1] == len(labs), (X.shape, len(labs))
        tj = jax.jit(lambda x, bg: terms(x, bg)); out = R.get('interp', {})
        for nm, xv in zip(nmz, X):
            if nm in out: continue
            T = {k: float(v) for k, v in tj(jnp.asarray(xv), big).items()}; hold.clear(); out[nm] = T
            R['interp'] = out; save(); log(stage='interp', name=nm, total=T['total'], prior=T['prior'], bbs=T['bbs'], data=T['total'] - T['prior'])
    if 'ridge' in STAGES:   # 12-15 both-free: Hessian columns of n50_raw / log_inv_total, profile curvature, ridge straightness
        NEW = ['n50_raw', 'log_inv_total']; inew = [li[n] for n in NEW]; R['ridge_idx'] = inew
        def _sites(x, bg):
            parts(x, None, {**small, **bg}); tr = hold.pop('tr'); o = {}
            for nm in NEW:
                s = tr[nm]; o[nm] = dict(type=s['type'], value=jnp.asarray(s['value']), lp=site_lp(s) if s['type'] == 'sample' else jnp.asarray(0.),
                                         loc=jnp.asarray(getattr(s['fn'], 'loc', jnp.nan)) if s['type'] == 'sample' else jnp.nan,
                                         scale=jnp.asarray(getattr(s['fn'], 'scale', jnp.nan)) if s['type'] == 'sample' else jnp.nan)
            return o
        _so = {k: {kk: (vv if isinstance(vv, str) else float(np.asarray(vv))) for kk, vv in v.items()} for k, v in jax.jit(_sites, static_argnums=())(x0, big).items()} if False else None
        _tr_eager = None
        try:
            parts(x0, None, {**small, **big}); _tr = hold.pop('tr')
            _so = {nm: dict(type=_tr[nm]['type'], value=float(np.asarray(_tr[nm]['value'])),
                            lp=(float(np.asarray(site_lp(_tr[nm]))) if _tr[nm]['type'] == 'sample' else None),
                            loc=(float(np.asarray(getattr(_tr[nm]['fn'], 'loc', np.nan))) if _tr[nm]['type'] == 'sample' else None),
                            scale=(float(np.asarray(getattr(_tr[nm]['fn'], 'scale', np.nan))) if _tr[nm]['type'] == 'sample' else None)) for nm in NEW}
        except Exception as ex:
            _so = dict(error=repr(ex))
        R['ridge_sites'] = _so; log(stage='ridge_sites', sites=_so); save()
        ftot = jax.jit(lambda x, bg: terms(x, bg)['total'])
        gfn = jax.jit(lambda x, bg: jax.value_and_grad(lambda xx: terms(xx, bg)['total'])(x))
        f0, g0 = gfn(x0, big); hold.clear(); g0 = np.asarray(g0); R['ridge_f0'] = float(f0); R['ridge_g_new'] = g0[inew].tolist()
        log(stage='ridge_g', f0=float(f0), g_new=g0[inew].tolist(), gnorm=float(np.linalg.norm(g0))); save()
        eps = float(os.environ.get('RF_RIDGE_EPS', '1e-3')); Hc = []
        for n, i in zip(NEW, inew):
            _hf = OUT / f'ridge_hcol_{n}_{TAG}.npy'
            if _hf.exists():
                h = np.load(_hf); Hc.append(h); log(stage='ridge_hcol_loaded', name=n); continue
            gp = np.asarray(gfn(x0.at[i].add(eps), big)[1]); hold.clear()
            gm = np.asarray(gfn(x0.at[i].add(-eps), big)[1]); hold.clear()
            h = (gp - gm) / (2 * eps); Hc.append(h); np.save(_hf, h)
            log(stage='ridge_hcol', name=n, hii=float(h[i]), finite=bool(np.all(np.isfinite(h)))); save()
        Hc = np.array(Hc)   # (2, n)
        M = np.load(os.environ['RF_MASS'], allow_pickle=True); Hoo = np.asarray(M['H']); xm = np.asarray(M['x0'])
        (OUT / f'ridge_labels_{TAG}.json').write_text(json.dumps(dict(labs=list(labs), x0=np.asarray(x0).tolist())))
        drop = [j for j, l in enumerate(labs) if j in inew]
        if len(labs) - len(drop) != Hoo.shape[0]:
            drop += [j for j, l in enumerate(labs) if any(l.startswith(p) for p in os.environ.get('RF_RIDGE_DROP', 'cbc_rate.').split(','))]
        keep = np.array([j for j in range(len(labs)) if j not in drop]); R['ridge_dropped'] = [labs[j] for j in drop]
        assert len(keep) == Hoo.shape[0], (len(keep), Hoo.shape, R['ridge_dropped'])
        R['ridge_free_extra'] = [labs[j] for j in drop if j not in inew]   # held at x0 in ridge steps
        xd = np.asarray(x0)[keep] - xm; R['ridge_x_vs_mass'] = dict(maxabs=float(np.max(np.abs(xd))), at=labs[keep[int(np.argmax(np.abs(xd)))]], corr=float(np.corrcoef(np.asarray(x0)[keep], xm)[0, 1]))
        log(stage='ridge_map', **R['ridge_x_vs_mass'])
        Hnn = Hc[:, inew]; Hno = Hc[:, keep]
        ev = np.linalg.eigvalsh(Hoo); R['ridge_Hoo_eig'] = [float(ev.min()), float(ev.max())]
        C = np.linalg.solve(Hoo, Hno.T)   # (n_o, 2): others' linear response per unit new coord = -C
        S = Hnn - Hno @ C; R['ridge_Hnn'] = Hnn.tolist(); R['ridge_schur'] = S.tolist()
        log(stage='ridge_schur', Hnn=Hnn.tolist(), S=S.tolist()); save()
        steps = [float(s) for s in os.environ.get('RF_RIDGE_STEPS', '-0.2,-0.1,0.1,0.2').split(',')]
        dirs = {'n50': np.array([1., 0.]), 'founders': np.array([0., 1.]), 'joint': np.array([1., 1.]) / np.sqrt(2)}
        out = {}
        for dn, u in dirs.items():
            for t in steps:
                dl = t * u; d = np.zeros(len(labs)); d[inew] = dl; d[keep] = -C @ dl
                fx = float(ftot(x0 + jnp.asarray(d), big)); hold.clear()
                df_fixed_pred = float(g0[inew] @ dl + .5 * dl @ Hnn @ dl)
                dfix = np.zeros(len(labs)); dfix[inew] = dl; ffix = float(ftot(x0 + jnp.asarray(dfix), big)); hold.clear()
                pred = float(g0 @ d + .5 * dl @ S @ dl)
                out[f'{dn}_{t:+.2f}'] = dict(ridge_actual=fx - float(f0), ridge_pred=pred, fixed_actual=ffix - float(f0), fixed_pred=df_fixed_pred, max_other_shift=float(np.max(np.abs(d[keep]))), other_shift_at=labs[keep[int(np.argmax(np.abs(d[keep])))]])
                log(stage='ridge_step', dir=dn, step=t, **out[f'{dn}_{t:+.2f}']); R['ridge_steps'] = out; save()
    R['hours'] = (time.time() - t0) / 3600; save(); log(stage='done', hours=R['hours'])


L.run_hmc = diag
if __name__ == '__main__':
    sys.argv = ['laplace_fit_diag.py'] + sys.argv[1:]
    L.main()
