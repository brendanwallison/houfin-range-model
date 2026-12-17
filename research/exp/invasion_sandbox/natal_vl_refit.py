"""Refit Veit & Lewis's (1996) juvenile kernel procedure on alternative BBL samples.

V&L: frequency distribution of distances of juveniles that moved (33 of 45; non-movers = recaptured at the same place),
modified Weibull f(d) = a / (b Gamma(1/a)) exp(-(d/b)^a), fitted by maximum likelihood; mean = b Gamma(2/a) / Gamma(1/a).
Published: a = .468, b = 41.056 km, mean 329.3 km.

Here: the same 1-D likelihood on movers (distance >= 1 km, i.e. not at the same location), with both (a, b) free and
with a fixed at .468 (the model's shape, so the fitted mean is directly the kernel's continuous mean).
"""
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, gammaincc
sys.path.insert(0, '/mnt/c/Dev/houfin-range-model/research/exp/invasion_sandbox')
import natal_table as nt

A0 = .468


def nll(params, d, a_fixed=None):
    if a_fixed is None:
        la, lb = params
        a = np.exp(la)
    else:
        (lb,) = params
        a = a_fixed
    b = np.exp(lb)
    return -np.sum(np.log(a) - lb - gammaln(1 / a) - (d / b) ** a)


def fit(d, a_fixed=None):
    if a_fixed is None:
        best = None
        for la0 in np.log([.3, .5, .8, 1.2]):
            r = minimize(nll, [la0, np.log(np.median(d))], args=(d,), method='Nelder-Mead',
                         options=dict(xatol=1e-8, fatol=1e-10, maxiter=20000))
            best = r if best is None or r.fun < best.fun else best
        a, b = np.exp(best.x)
    else:
        r = minimize(nll, [np.log(np.median(d))], args=(d, a_fixed), method='Nelder-Mead',
                     options=dict(xatol=1e-10, fatol=1e-12))
        a, b = a_fixed, np.exp(r.x[0])
        best = r
    mean = b * np.exp(gammaln(2 / a) - gammaln(1 / a))
    sf = lambda x: gammaincc(1 / a, (x / b) ** a)
    return dict(a=a, b=b, mean=mean, gt483=sf(483), gt700=sf(700), nll=best.fun)


def boot_mean(d, a_fixed=None, n=400, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = rng.choice(d, size=len(d), replace=True)
        try:
            out.append(fit(s, a_fixed)['mean'])
        except Exception:
            pass
    return np.percentile(out, [5, 50, 95])


def main():
    df = nt.load()
    lon = lambda m: m.lon_dd_b
    samples = []
    # V&L reproduction: Massachusetts young <= 1990, any season, any later month (closest to their n = 45)
    ma = lambda m: m[(m.iso_subdivision_b == 'US-MA') & (m.event_year_b <= 1990)]
    samples.append(('MA young <=1990, any season, any later month (V&L reproduction)',
                    ma(nt.pairs(df, band_months=(1, 12), enc_months=(1, 12), min_gap=0))))
    samples.append(('MA young <=1990, any season, >= 1 calendar yr',
                    ma(nt.pairs(df, band_months=(1, 12), enc_months=(1, 12), min_gap=1))))
    nat = nt.pairs(df)                                   # natal: banded Apr-Sep, first encounter Apr-Jul of a later year
    samples.append(('MA young <=1990, natal (breeding season)', ma(nat)))
    samples.append(('BBL natal, East (>= 80 W)', nat[lon(nat) >= -80]))
    samples.append(('BBL natal, central-East (95-80 W)', nat[(lon(nat) < -80) & (lon(nat) >= -95)]))
    samples.append(('BBL natal, all east of 95 W', nat[lon(nat) >= -95]))
    samples.append(('BBL natal, all regions', nat))
    print('sample | n | movers (>=1 km) | free fit: a, b, mean, >483, >700 | a fixed .468: mean [90% boot] | max km')
    for name, m in samples:
        m = m[m.d.notna()]
        d = m.d.values[m.d.values >= 1.0]
        if len(d) < 5:
            print(f'{name} | {len(m)} | {len(d)} | too few movers'); continue
        f = fit(d)
        g = fit(d, A0)
        bq = boot_mean(d, A0)
        print(f'{name} | {len(m)} | {len(d)} | a {f["a"]:.3f}, b {f["b"]:.1f}, mean {f["mean"]:.0f}, '
              f'{f["gt483"]:.3f}, {f["gt700"]:.3f} | {g["mean"]:.0f} [{bq[0]:.0f}, {bq[2]:.0f}] '
              f'(b {g["b"]:.1f}; >483 {g["gt483"]:.3f}) | {d.max():.0f}')


if __name__ == '__main__':
    main()
