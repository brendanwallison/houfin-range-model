"""Compare SMC reference candidates from 1,000 independent reference draws (vi_fit laplace eval): l = log target - log psi.
First tempering step from the reference: largest db with ESS(exp(db*l)) / n >= .8 (pws10's ESS target), ESS along a b grid, k_hat."""
import json, sys, numpy as np
V = '/mnt/e/Datasets/houfin/grid54/sandbox/VI_DWNS/'
def ess(lw):
    lw = lw - lw.max(); w = np.exp(lw); return w.sum() ** 2 / (w ** 2).sum()
for t in sys.argv[1:]:
    D = V + t + '/'; r = json.load(open(D + 'result.json')); z = np.load(D + 'draws.npz'); U = z['U_abs']; lq = z['logq_u']
    l = -U - lq; fin = np.isfinite(l); n = len(l); l = np.where(fin, l, -np.inf)
    lo, hi = 0.0, 1.0
    for _ in range(60):
        m = .5 * (lo + hi)
        if ess(m * l[fin]) / n >= .8 and (~fin).sum() == 0 or (ess(m * l[fin]) * fin.mean() / n >= .8):
            lo = m
        else:
            hi = m
    grid = [1e-4, 1e-3, 1e-2, .05, .1, .3, 1]
    print(f"{t:20s} k_hat {r['k_hat']:6.2f} nonfinite {int((~fin).sum()):3d} wall(U>=optimum+3.2k) {int((U >= 214650).sum()):3d} | first db at ESS .8: {lo:.3g} | "
          + ' '.join(f'ESS@{b:g}={ess(b * l[fin]) * fin.mean():.0f}' for b in grid) + f" | U q50 {np.median(U[np.isfinite(U)]):.0f} q95 {np.percentile(U[np.isfinite(U)], 95):.0f}")
