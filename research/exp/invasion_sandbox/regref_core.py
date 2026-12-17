"""regref add-on (2026-11-19): FALLBACK kernels for the small eastern-core groups (pre-registration amendment REF-A1).
East-core juveniles (16 records, 1 cell leaver) cannot identify a free shape; the pre-registered 11-11 West rule is applied:
shape fixed at the East-all Sp shape (point / upper-profile a), b fitted on the East-core records (Sp; 90% profile on the mean;
upper = the profile's upper bound at that shape). Adults East-core / East-all likewise when the free shape is unstable.
Reuses regref_kernels.py's definitions (executed up to the group loop). Usage: python regref_core.py KERN_DIR
"""
import os, sys, json
import numpy as np
KD = sys.argv[1]
src = open('/mnt/c/Dev/houfin-range-model/research/exp/invasion_sandbox/regref_kernels.py').read()
sys.argv = [sys.argv[0], KD + '/_core_scratch']
exec(compile(src.split('\nrows = {}\n')[0], 'regref_kernels_defs', 'exec'))
from scipy.optimize import minimize_scalar
K = json.load(open(f'{KD}/kernels.json'))['groups']
P('\n== EAST-CORE / small-group FALLBACK (shape fixed at the East-all Sp shape; b fitted; Sp)')
out = {}
for age, rg, df in GROUPS:
    if rg not in ('East-core', 'East-all', 'West'):
        continue
    ref = K.get(f'{age}|East-all', {})
    if 'Sp_a' not in ref:
        continue
    g_ = G(df, 'Sp', age, rg)
    for lab, ae in (('point', ref['Sp_a']), ('upper', ref.get('Spup_a', np.nan))):
        rr = minimize_scalar(lambda lm: nll_full(g_, lm, np.log(ae)), bounds=(np.log(.01), np.log(2e4)), method='bounded')
        f0 = dict(mean=float(np.exp(rr.x)), nll=float(rr.fun)); iv = interval_full(g_, f0, a_fixed=ae)
        mu = f0['mean'] if lab == 'point' else iv['hi']; bb = float(b_of_mean(mu, ae))
        ks, ps = stats([(1, ae, bb)]), stats([(1, ae, bb)], S_curve('Sp', age, rg))
        out[f'{age}|{rg}|{lab}'] = dict(a=ae, b=bb, mean=mu, fit_mean=f0['mean'], lo=iv['lo'], hi=iv['hi'], nll=f0['nll'],
                                        **{f'k_{k}': v for k, v in ks.items()}, **{f'pred_{k}': v for k, v in ps.items()}, **observed(df))
        P(f'  {age} {rg} @ East-all {lab} shape a {ae:.3f}: mean {f0["mean"]:.1f} [90% {iv["lo"]:.1f}, {iv["hi"]:.1f}] -> used {mu:.1f} (b {bb:.4g})'
          f' | k {fmt(ks)} | records stay {observed(df)["stay"]:.3f}, leavers {observed(df)["leavers"]}/{len(df)}')
json.dump(out, open(f'{KD}/fallback_core.json', 'w'), indent=1, default=float)
# West juvenile fallback under Sx (East-all Sx shape), for the Sx sensitivity variant
dfw = [d for a_, r_, d in GROUPS if a_ == 'juv' and r_ == 'West'][0]; gw = G(dfw, 'Sx', 'juv', 'West')
aex = K['juv|East-all']['Sx_a']
rr = minimize_scalar(lambda lm: nll_full(gw, lm, np.log(aex)), bounds=(np.log(.01), np.log(2e4)), method='bounded')
bb = float(b_of_mean(float(np.exp(rr.x)), aex))
out['juv|West|Sx_point'] = dict(a=aex, b=bb, mean=float(np.exp(rr.x)), **{f'k_{k}': v for k, v in stats([(1, aex, bb)]).items()})
P(f'  juv West @ East-all Sx shape a {aex:.3f}: mean {np.exp(rr.x):.1f} (b {bb:.4g}); k {fmt(stats([(1, aex, bb)]))}')
# tail variant at 4% beyond 1000 km (the fitted single kernel already puts ~1.4% there, so 1% is not a heavier tail)
dfE = [d for a_, r_, d in GROUPS if a_ == 'juv' and r_ == 'East-all'][0]; gE = G(dfE, 'Sp', 'juv', 'East-all')
TA, TB = 1.0, 500.0
for target in (.02, .04):
    w = .15 if target == .02 else .3
    for _ in range(8):
        f = fit_full(gE, tail=(w, TA, TB)); comps = [(1 - w, f['a'], f['b']), (w, TA, TB)]
        w = float(np.clip(w * target / max(stats(comps)['gt1000'], 1e-12), 0, .8))
    f = fit_full(gE, tail=(w, TA, TB)); comps = [(1 - w, f['a'], f['b']), (w, TA, TB)]
    ks, ps = stats(comps), stats(comps, S_curve('Sp', 'juv', 'East'))
    out[f'tail|{target}'] = dict(w=w, a=f['a'], b=f['b'], short_mean=f['mean'], nll=f['nll'], dnll=f['nll'] - K['juv|East-all']['Sp_nll'],
                                 **{f'k_{k}': v for k, v in ks.items()}, **{f'pred_{k}': v for k, v in ps.items()})
    P(f'  tail {target}: w {w:.4f}, short a {f["a"]:.3f} b {f["b"]:.4g} mean {f["mean"]:.1f}; nll +{f["nll"] - K["juv|East-all"]["Sp_nll"]:.2f}; '
      f'k {fmt(ks)} | pred {fmt(ps)}')
json.dump(out, open(f'{KD}/fallback_core.json', 'w'), indent=1, default=float)
