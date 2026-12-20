"""Top-left quadrant (potential growth < 1, C >= 1, 2010-25): do movers from these cells survive better away than at home?
Per cell and year at the fitted state: juvenile movers' mean journey survival Qbar = (g_j - stayers) / p_j (g_j from one VJP of the
linear movement step at ones) vs home juvenile survival S_j; adult movers' mean relative factor (g_a - (1 - p_a)) / p_a (the step scales
adult arrivals by Qa / Sa_home) -> > 1 = movers do better than stayers. Breeder-weighted means 2010-25 by quadrant."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from core import jnp, af
import jax
import contribution_budget_pnk as CB
M = core.Model(); P = core.load_params(core.MAP_PARAMS); R = M.run(P, audit=False); x, states = R['x'], R['states']
ctx = CB.pp_context(af, x, states); lr, lc = ctx['lr'], ctx['lc']; has_res = ctx['res'] is not None
yrs = np.asarray(M.years).astype(int); C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'
m = np.load(f'{C}/MAP.npz', allow_pickle=True); ty = (yrs >= 2010) & (yrs <= 2025)
occ = (m['mated'][ty].astype(np.float32) >= .5).mean(0) >= .5; Cc = np.nan_to_num(m['C_2010_2025'], nan=-1.); lp = m['lampot_2010_2025']
Q = {'TL': occ & (lp < 1) & (Cc >= 1), 'BL': occ & (lp < 1) & (Cc < 1), 'TR': occ & (lp >= 1) & (Cc >= 1), 'BR': occ & (lp >= 1) & (Cc < 1)}
@jax.jit
def one(t, a, j, Rr):
    sa, sj, f, k, c, move, diag, cs, probs = CB.pp_setup(af, x, ctx, t, a, j, Rr if has_res else None)
    tot = lambda aa, jj: sum(jnp.sum(v) for v in move(aa, jj))
    _, vjp = jax.vjp(tot, jnp.ones_like(a), jnp.ones_like(j)); ga, gj = vjp(1.)
    pa, pj = probs['pa'], probs['pj']
    qj = jnp.where(pj > 1e-9, (gj - (1. - pj)) / jnp.maximum(pj, 1e-9), jnp.nan); fa = jnp.where(pa > 1e-9, (ga - (1. - pa)) / jnp.maximum(pa, 1e-9), jnp.nan)
    return (qj / jnp.maximum(sj, 1e-9))[lr, lc], fa[lr, lc], pj[lr, lc], pa[lr, lc]
na, nj = jnp.asarray(states[1]), jnp.asarray(states[2]); RR = jnp.asarray(states[3]) * na if has_res else None
QJ, FA, PJ, PA, W = [], [], [], [], []
for t in np.flatnonzero(ty):
    qj, fa, pj, pa = one(int(t), na[t - 1], nj[t - 1], RR[t - 1] if has_res else jnp.zeros_like(na[0]))
    QJ.append(np.asarray(qj)); FA.append(np.asarray(fa)); PJ.append(np.asarray(pj)); PA.append(np.asarray(pa)); W.append(np.asarray(na[t - 1])[np.asarray(lr), np.asarray(lc)])
QJ, FA, PJ, PA, W = map(np.stack, (QJ, FA, PJ, PA, W))
out = {}
for k, mk in Q.items():
    w = W[:, mk]; f = lambda v: float(np.nansum(v[:, mk] * w) / np.nansum(np.where(np.isfinite(v[:, mk]), w, 0)))
    out[k] = dict(cells=int(mk.sum()), juv_mover_surv_over_home=f(QJ), adult_mover_factor=f(FA), p_leave_juv=f(PJ), p_leave_ad=f(PA),
                  C_minus_lampot_median=float(np.median((Cc - lp)[mk])))
    print(k, json.dumps(out[k]))
json.dump(out, open('/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/tl_check.json', 'w'), indent=1)
