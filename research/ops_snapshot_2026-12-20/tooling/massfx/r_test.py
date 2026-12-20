"""r_test.py (ledger 715 item 4): why is realized leaving above landing leaving (r > 1)?
Closed form (contribution_budget_pnk.pp_self_weights, Qk = 1, as A1's prior): own-cell share of a unit of departers
  ou = no settlement (landing), os = window settlement with the fitted K, os_flat = window settlement with K uniform on land.
r = sum_w (1 - os) / sum_w (1 - ou), w = breeders 2010-25 in the rate's cell set (native core iota = 1 / outside iota = 0).
If r_flat ~ r, capacity heterogeneity is not the cause; window smoothing of a kernel peaked at the own cell is."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from core import jnp, af
import contribution_budget_pnk as CB

M = core.Model(); P = core.load_params(os.environ['FF_MAP_PARAMS']); R = M.run(P, audit=False); x, states = R['x'], R['states']
ctx = CB.pp_context(af, x, states); lr, lc, land, zero = ctx['lr'], ctx['lc'], ctx['land'], ctx['zero']; rw = ctx['r']
yrs = np.asarray(M.years).astype(int); sel = np.flatnonzero((yrs >= 2010) & (yrs <= 2025))
w = x.get('juvenile_kernel_weights'); w = None if w is None else (w if np.ndim(w) == 1 else None)
io = ctx['iota']; sets = {'nat': (io >= 1 - 1e-9) * land, 'out': (io <= 1e-9) * land}
KK = {('out', 'juv'): (ctx['kr_j'], x['juvenile_edge_correction_stack'], w), ('out', 'ad'): (ctx['kr_a'], x['adult_edge_correction'], None),
      ('nat', 'juv'): (ctx['kr_jn'], ctx['juve_n'], w), ('nat', 'ad'): (ctx['kr_an'], ctx['ade_n'], None)}
one = lambda kr: jnp.ones((kr.shape[0],) + land.shape)
out = {'doset': bool(ctx['doset']), 'window_r': rw}
for (rg, ak), (kr, ed, ww) in KK.items():
    Q1 = one(kr); ou = CB.pp_self_weights(kr, ed, Q1, land, None, rw, False, ww)
    osf = CB.pp_self_weights(kr, ed, Q1, land, land * 1., rw, True, ww)
    num = den = numf = 0.; os_w = ou_w = osf_w = W = 0.
    Ktot_share = 0.
    for i in sel:
        K = zero.at[lr, lc].set(x['K_flat'][i]); os_ = CB.pp_self_weights(kr, ed, Q1, land, K, rw, ctx['doset'], ww)
        wi = zero.at[lr, lc].set(np.asarray(states[1])[i, np.asarray(lr), np.asarray(lc)] if np.asarray(states[1]).ndim == 2 else np.asarray(states[1])[i][np.asarray(lr), np.asarray(lc)]) * sets[rg]
        num += float(jnp.sum(wi * (1 - os_))); den += float(jnp.sum(wi * (1 - ou))); numf += float(jnp.sum(wi * (1 - osf)))
        os_w += float(jnp.sum(wi * os_)); ou_w += float(jnp.sum(wi * ou)); osf_w += float(jnp.sum(wi * osf)); W += float(jnp.sum(wi))
        S = CB.af_box_sum(K, rw); Ktot_share += float(jnp.sum(wi * jnp.where(S > 0, K / jnp.maximum(S, 1e-30), 0.)))
    out[f'{rg}_{ak}'] = dict(r=num / den, r_flatK=numf / den, own_landing=ou_w / W, own_settled=os_w / W, own_settled_flatK=osf_w / W,
                             own_K_share_of_window=Ktot_share / W, window_cells=(2 * rw + 1) ** 2)
    print(rg, ak, json.dumps({k: round(v, 4) for k, v in out[f'{rg}_{ak}'].items()}), flush=True)
json.dump(out, open('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/r_test.json', 'w'), indent=1)
