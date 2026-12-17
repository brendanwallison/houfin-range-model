"""Learned-kernel table (vl_master, 31 sub-samples, r floor .87 km) vs the exact cell-integrated master (regref_build.master),
at table nodes: shapes .16-.6 (the table's lowest shape is .16; a .12 is clipped to .161 by the model) x mean distances 10-300 km
(b = the table node nearest b(mean, a)). Metrics: own-cell mass, P(cell-centre distance > 54, > 108, > 500 km), mean distance.
Usage: python regref_tablecheck.py OUT.csv"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, '/mnt/c/Dev/houfin-range-model/research/exp/invasion_sandbox')
sys.argv = [sys.argv[0], 'x', sys.argv[1]] if len(sys.argv) > 1 else sys.argv
import regref_build as rb
from scipy.special import gammaln
z = np.load(rb.TAB); ag, lb, rk = z['a_grid'], z['logb_grid'], z['r_km'].astype(np.float64)
rows = []
for a in [x for x in ag if x <= .61]:
    for mu in (10., 30., 100., 300.):
        b = mu * np.exp(gammaln(1 / a) - gammaln(2 / a)); ib = int(np.argmin(abs(lb - np.log(b)))); bn = float(np.exp(lb[ib]))
        mu_n = bn * np.exp(gammaln(2 / a) - gammaln(1 / a))
        K, _ = rb.master([(1.0, a, bn)]); T = z['table'][list(ag).index(a), ib].astype(np.float64); T /= T.sum()
        m = lambda X: dict(own=X[0, 0], p54=X[rk > 54.1].sum(), p108=X[rk > 108.1].sum(), p500=X[rk > 500].sum(), mean=(X * rk).sum())
        e, t = m(K), m(T)
        rows.append(dict(a=a, b=bn, mean_node=mu_n, **{f'exact_{k}': v for k, v in e.items()}, **{f'table_{k}': v for k, v in t.items()}))
        print(f'a {a:.3f} mean {mu_n:6.1f} (b {bn:.3g}): own exact {e["own"]:.3f} table {t["own"]:.3f} | >54 {e["p54"]:.3f}/{t["p54"]:.3f} | '
              f'>108 {e["p108"]:.3f}/{t["p108"]:.3f} | >500 {e["p500"]:.4f}/{t["p500"]:.4f} | mean {e["mean"]:.0f}/{t["mean"]:.0f}', flush=True)
pd.DataFrame(rows).to_csv(sys.argv[-1], index=False, float_format='%.5g')
