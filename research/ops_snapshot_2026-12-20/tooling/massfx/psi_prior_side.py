"""B1 prior, prior-side inputs only (12-08 redo). Adult kernel at the prior means (shape mode 1.0, mean 100 km: exponential radial
distance), cell-integrated on the 54-km lattice by Monte Carlo; settlement in a uniform-capacity landscape (3x3 window, equal weights);
adult leaving prior modes (all adults, landing-based): native .05, outside .075; Sa bracket .4/.5/.6 (no cited House Finch value in the vault)."""
import numpy as np
from scipy.optimize import brentq
rng = np.random.default_rng(1); n = 4_000_000; cell = 54.
x0, y0 = rng.uniform(0, cell, n), rng.uniform(0, cell, n)
r = rng.exponential(100., n); th = rng.uniform(0, 2 * np.pi, n)     # radial distance pdf exp(-r/b) with b = mean = 100 km (a = 1)
dx = np.floor((x0 + r * np.cos(th)) / cell).astype(int); dy = np.floor((y0 + r * np.sin(th)) / cell).astype(int)
k0 = np.mean((dx == 0) & (dy == 0)); m3 = np.mean((np.abs(dx) <= 1) & (np.abs(dy) <= 1))
own_after = m3 / 9.                                                   # uniform window: a lander in i ends in each of its 9 window cells w.p. 1/9
ratio = (1 - own_after) / (1 - k0)
print(f'adult prior-mean kernel: own-cell mass k0 {k0:.3f}, 3x3 mass {m3:.3f}; after uniform settlement own {own_after:.3f}; realized/landing leaving x{ratio:.3f}')
def f_site(psi, m, Sa, gmax=12, amax=15):
    a = np.arange(1, amax + 1); wa = Sa ** (a - 1); wa /= wa.sum()
    g = np.arange(1, gmax + 1); vg = Sa ** g; vg /= vg.sum()
    R = 1 - (1 - psi) ** a
    P = np.empty(gmax + 1); P[0] = 1.
    for k in range(1, gmax + 1):
        P[k] = m * (psi + (1 - psi) * P[k - 1])
    return float((wa[:, None] * vg[None] * (R[:, None] + (1 - R[:, None]) * P[None, 1:])).sum())
def Rbar(psi, Sa, amax=15):
    a = np.arange(1, amax + 1); wa = Sa ** (a - 1); wa /= wa.sum(); return float((wa * (1 - (1 - psi) ** a)).sum())
def solve(f, Lpop, Sa):
    # feasible psi: mobile realized leaving L_pop / (1 - Rbar) x ratio <= 1
    pmax = brentq(lambda q: Lpop / max(1 - Rbar(q, Sa), 1e-9) * ratio - 1., 1e-6, .999999) if Lpop * ratio < 1 else 0.
    def gap(psi):
        m = 1 - Lpop / (1 - Rbar(psi, Sa)) * ratio
        return f_site(psi, m, Sa) - f
    lo, hi = 1e-6, pmax * (1 - 1e-9)
    g0 = gap(lo)
    if g0 >= 0:
        return 0.0                                  # psi = 0 already gives at least f
    try:
        return brentq(gap, lo, hi)
    except ValueError:
        return float('nan')                         # f not reachable below the feasibility bound
print('f_site at psi = 0:', {L: round(f_site(1e-6, 1 - L * ratio, .5), 3) for L in (.025, .05, .075, .1125)})
print('psi solving at-site share f, by (adult leaving prior L_pop x scale, Sa):')
for lab, L in (('native .05', .05), ('outside .075', .075)):
    for sc in (.5, 1., 1.5):
        for Sa in (.4, .5, .6):
            row = ' '.join(f'f{f:.3f}:{solve(f, L * sc, Sa):.3f}' for f in (.98, .97, .96, .946, .93, .92, .90))
            print(f'  {lab} x{sc:<3} Sa {Sa}: {row}')
