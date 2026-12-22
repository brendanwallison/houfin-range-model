"""herr/spread_4fn.py (12-21, ledger row 1276 pre-registered rule): flow spread vs the spread implied by the leader's held-value refits.
For each direction, implied marginal SD from each refit = |theta_hold - theta_hat| / sqrt(2 * dCost) (profile, quadratic), constrained scale;
ratio r = flow SD / median implied SD over holds with dCost <= 15. usage: spread_4fn.py OUT.json DRAWDIR [DRAWDIR ...]  (VI_4FN subdirs)"""
import sys, os, json, numpy as np, jax, jax.numpy as jnp
sys.path.insert(0, os.environ['FINALFIG_DIR']); import core
sys.path.insert(0, '/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/herr/dm'); import draws as DR
V = '/mnt/e/Datasets/houfin/grid54/sandbox/VI_4FN/'
out, dirs = sys.argv[1], sys.argv[2:]
# held-value refits (CPU cost deltas vs the leader 211,560.84; ledger rows 1245-1274); alpha_j filled from 4FNJ27/J26F when read
HOLDS = {'native_leave_juv': [(.15, 2.8), (.349, 9.1)], 'else_leave_juv': [(.20, 9.4), (.37, 7.0), (.45, 26.0)],
         'else_leave_ad': [(.14, 4.4), (.33, 1.5), (.45, 8.0)], 'native_leave_ad': [(.25, 1.9), (.50, 2.1)],
         'n50_raw': [(-4.4, 13.4), (-3.8, 4.5), (-3.6, 17.5)], 'alpha_j': json.loads(os.environ.get('AJ_HOLDS', '[[2.7, 0.4], [2.6, 0.8], [2.3, 3.4], [2.45, 1.9], [3.2, 1.2]]'))}
SINK = ('native_leave_juv', 'else_leave_juv', 'n50_raw', 'alpha_j')
M = core.Model(); MAP = core.load_params(core.MAP_PARAMS); dm = DR.DrawMap(M, MAP); nc = dm.nc
X = []; U = []
for d in dirs:
    z = np.load(V + d + '/draws.npz'); ok = np.isfinite(z['U_abs']); X.append(z['x'][ok][:, :nc]); U.append(z['U_abs'][ok])
X = np.concatenate(X); U = np.concatenate(U)
f = jax.jit(jax.vmap(lambda v: {k: dm.coords.constrain(v)[k] for k in HOLDS}))
C = {k: np.asarray(v).reshape(len(X), -1)[:, 0] for k, v in f(jnp.asarray(X)).items()}
res = {'n_draws': int(len(X)), 'U_q': np.percentile(U, [5, 50, 95]).round(1).tolist(), 'dirs': dirs, 'rows': {}}
for k, hs in HOLDS.items():
    th = float(np.asarray(MAP[k]).ravel()[0]); c = C[k]; sd = float(c.std())
    imp = [abs(v - th) / np.sqrt(2 * dc) for v, dc in hs if 0 < dc <= 15]
    r = sd / float(np.median(imp)) if imp else None
    cover = {f'{v:g}': float(np.mean(c <= v) if v < th else np.mean(c >= v)) for v, dc in hs}
    res['rows'][k] = dict(map=th, flow_mean=float(c.mean()), flow_sd=sd, q05=float(np.percentile(c, 5)), q95=float(np.percentile(c, 95)),
                          implied=[float(i) for i in imp], ratio=r, tail_mass_beyond_hold=cover, sink_relevant=k in SINK)
    print(f"{k:18s} map {th:8.4f} flow mean {c.mean():8.4f} sd {sd:.4f} 5-95 {np.percentile(c,5):.4f}-{np.percentile(c,95):.4f} implied {np.round(imp,4)} ratio {r if r is None else round(r,2)} beyond {cover}")
json.dump(res, open(V + out, 'w'), indent=1); print('wrote', V + out)
