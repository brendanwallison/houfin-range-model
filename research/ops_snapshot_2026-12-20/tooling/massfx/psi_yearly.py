"""B1 prior derivation (12-08): yearly settling probability psi from Purple Finch breeding re-encounters (Wilson & Brown 2012 p.7:
4,952 of 5,235 = 94.6% at the original banding site), using CAND2_F's own adult age structure and mobile-adult cell keeping."""
import numpy as np
from scipy.optimize import brentq
z = np.load('/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache/MAP.npz', allow_pickle=True)
yrs = np.arange(1902, 2026); NA = z['Na'].astype(float)
ERAS = [(1966, 1993), (1994, 2009), (2010, 2025)]
res_in = z['audit_resident_share_input'].astype(float); pdep = z['audit_departure_p_adult'].astype(float); sr = z['audit_self_return_adult'].astype(float)
out = {}
for i, (lo, hi) in enumerate(ERAS):
    tt = (yrs >= lo) & (yrs <= hi); w = NA[tt]; W = w.sum()
    pm = np.clip(pdep[tt] / np.maximum(1 - res_in[tt], 1e-9), 0, 1)
    p_mob = (pm * w).sum() / W; s_ret = (np.nan_to_num(sr[tt]) * w).sum() / W
    m = 1 - (pm * (1 - np.nan_to_num(sr[tt])) * w).sum() / W              # yearly cell-keeping of a mobile adult (after settlement)
    Sa = (z['Sa_era'][2 + i] * NA[tt].mean(0)).sum() / NA[tt].mean(0).sum()
    out[(lo, hi)] = (p_mob, s_ret, m, Sa)
    print(f'{lo}-{hi}: mobile departure {p_mob:.3f}, self-return {s_ret:.3f}, mobile keeps cell m {m:.3f}, adult survival Sa {Sa:.3f}')
def f_site(psi, m, Sa, gmax=12, amax=15):
    a = np.arange(1, amax + 1); wa = Sa ** (a - 1); wa /= wa.sum()                 # breeding-age structure (stationary)
    g = np.arange(1, gmax + 1); vg = Sa ** g; vg /= vg.sum()                         # gap to re-encounter: must survive each year
    R = 1 - (1 - psi) ** a                                                          # resident share at age a (draw after each winter)
    P = np.empty(gmax + 1); P[0] = 1.
    for k in range(1, gmax + 1):
        P[k] = m * (psi + (1 - psi) * P[k - 1])                                     # mobile at banding, still at site after k years
    return float((wa[:, None] * vg[None] * (R[:, None] + (1 - R[:, None]) * P[None, 1:])).sum())
for key, (p_mob, s_ret, m, Sa) in out.items():
    sol = {}
    for f in (.946, .92, .90, .88, .85):
        try:
            sol[f] = brentq(lambda q: f_site(q, m, Sa) - f, 1e-4, 1 - 1e-6)
        except ValueError:
            sol[f] = float('nan')
    print(key, 'psi for at-site share', ' '.join(f'{f:.3f}->{v:.3f}' for f, v in sol.items()), '| f_site at psi=0:', round(f_site(1e-6, m, Sa), 3))
