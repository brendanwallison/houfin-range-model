"""Region-specific BBL dispersal kernels (2026-11-11, regk project; pre-registration ~21:20 in SANDBOX_INVASION_SHAPE_2026-11).

Full 1-D modified Weibull f(d) ~ exp(-(d/b)^a) (Veit & Lewis 1996), a AND b free, fitted to movers (d >= 1 km) with the
land-annulus correction of natal_corrected_fit.py (g_i(d) = w(d) L_i(d) / Z_i; no reporting term). Groups: juveniles
(natal: banded HY/local Apr-Sep, first re-encounter in the window of a later year) and adults (AHY/SY/ASY/ATY banded Apr-Jul,
first re-encounter in the window of a later year) x West (banding lon < 100 W) / East (east of 95 W; >= 80 W also).
Window May-Jul primary, Apr-Jul sensitivity. 90% profile interval on the mover mean (log a profiled) and a 400-draw
bootstrap of (a, mean). Kernel choice (user): mover mean at the UPPER profile bound, (a, b) = the profile point there.
West fallback: free shape unstable -> the East shape, b only.
Also: V&L's procedure on the adult seasonal records (task 1b: free a and a fixed .859), stay shares (same 10-min block,
same 54-km model cell), and model translations of each chosen kernel (own-cell mass k0, cell-leaver mean; _vlF replica).

Usage (WSL venv, CPU): NBOOT=400 taskset -c 8-23 python regk_bbl_fit.py [OUT_DIR]
"""
import os, sys, json, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar, brentq

sys.path.insert(0, '/mnt/c/Dev/houfin-range-model/research/exp/invasion_sandbox')
import natal_corrected_fit as ncf
import natal_table as nt

OUT = sys.argv[1] if len(sys.argv) > 1 else '/mnt/e/Datasets/houfin/grid54/sandbox/REGK/bbl'
LAND_CACHE = '/mnt/e/Datasets/houfin/grid54/sandbox/NATAL_CORRECTED/land_005deg.npy'
NBOOT = int(os.environ.get('NBOOT', 400))
NPROC = int(os.environ.get('NPROC', 8))
Z90 = ncf.Z90
LA_LO, LA_HI = np.log(.08), np.log(6.0)        # log-a search range


def nll_free(D, lm, la):
    a = np.exp(la)
    return ncf.nll(D, [(1.0, a, ncf.b_of_mean(np.exp(lm), a))], None)


def fit_free(D, starts=None):
    starts = starts or [[np.log(m), np.log(a)] for m in (5, 20, 80, 200) for a in (.3, .5, .8, 1.5)]
    best = None
    for s in starts:
        r = minimize(lambda t: nll_free(D, min(t[0], np.log(ncf.MCAP)), np.clip(t[1], LA_LO, LA_HI)), s, method='Nelder-Mead',
                     options=dict(xatol=1e-7, fatol=1e-9, maxiter=6000, maxfev=6000))
        if best is None or r.fun < best.fun:
            best = r
    lm, la = min(best.x[0], np.log(ncf.MCAP)), float(np.clip(best.x[1], LA_LO, LA_HI))
    return dict(mean=float(np.exp(lm)), a=float(np.exp(la)), b=float(ncf.b_of_mean(np.exp(lm), np.exp(la))), nll=float(best.fun),
                a_at_bound=bool(la <= LA_LO + 1e-3 or la >= LA_HI - 1e-3))


def prof_a(D, lm):
    r = minimize_scalar(lambda la: nll_free(D, lm, la), bounds=(LA_LO, LA_HI), method='bounded', options=dict(xatol=1e-6))
    return float(r.fun), float(r.x)


def fit_fixed(D, a):
    r = minimize_scalar(lambda lm: ncf.nll(D, [(1.0, a, ncf.b_of_mean(np.exp(lm), a))], None), bounds=(np.log(.5), np.log(5000)),
                        method='bounded', options=dict(xatol=1e-7))
    return dict(mean=float(np.exp(r.x)), a=a, b=float(ncf.b_of_mean(np.exp(r.x), a)), nll=float(r.fun))


def profile(D, f0, a_fixed=None):
    """90% profile interval on the mean; returns lo, hi and the profile a at each bound."""
    lm0 = np.log(f0['mean'])
    if a_fixed is None:
        pf = lambda lm: prof_a(D, lm)
    else:
        pf = lambda lm: (float(ncf.nll(D, [(1.0, a_fixed, ncf.b_of_mean(np.exp(lm), a_fixed))], None)), np.log(a_fixed))
    base = min(f0['nll'], pf(lm0)[0])
    g = lambda lm: pf(lm)[0] - base - Z90
    out = []
    for sgn in (-1, 1):
        lo, found = lm0, np.nan
        for step in (.05, .1, .2, .4, .8, 1.6, 3.2):
            x = lm0 + sgn * step
            if x > np.log(ncf.MCAP) or x < np.log(.3):
                break
            if g(x) > 0:
                found = brentq(g, min(lo, x), max(lo, x), xtol=1e-7); break
            lo = x
        out.append(found)
    a_lo = np.exp(pf(out[0])[1]) if np.isfinite(out[0]) else np.nan
    a_hi = np.exp(pf(out[1])[1]) if np.isfinite(out[1]) else np.nan
    return dict(lo=float(np.exp(out[0])) if np.isfinite(out[0]) else np.nan, hi=float(np.exp(out[1])) if np.isfinite(out[1]) else np.nan,
                a_lo=float(a_lo), a_hi=float(a_hi))


def _boot_one(args):
    d, Lr, seed, a_fixed = args
    rng = np.random.default_rng(seed)
    ij = rng.integers(0, len(d), len(d))
    Db = ncf.Data(d[ij], Lr[ij])
    if a_fixed is not None:
        f = fit_fixed(Db, a_fixed)
    else:
        f = fit_free(Db, starts=[[np.log(m), np.log(a)] for m in (10, 60, 200) for a in (.4, .8, 1.5)])
    return f['mean'], f['a']


def boot(D, a_fixed=None):
    from multiprocessing import Pool
    with Pool(NPROC) as pool:
        out = pool.map(_boot_one, [(D.d, D.Lr, 5000 + i, a_fixed) for i in range(NBOOT)])
    return np.array(out)


def k0_leaver(a, b):
    den, num = ncf.leaver_stats(a, b)
    return 1.0 - den, num / den


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    log = open(f'{OUT}/report.txt', 'w')

    def P(*x):
        s = ' '.join(str(v) for v in x); print(s, flush=True); log.write(s + '\n'); log.flush()

    M = ncf.land_raster(cache=LAND_CACHE)
    df = ncf.load_full()
    W57, W47 = (5, 7), (4, 7)
    S = {('juv', w): ncf.pairs(df, ncf.JUV, (4, 9), w) for w in (W57, W47)}
    S.update({('adult', w): ncf.pairs(df, ncf.ADULT, (4, 7), w) for w in (W57, W47)})
    # same 54-km model cell (natal_table's raster rule)
    import rasterio
    from rasterio.warp import transform as crs_transform
    with rasterio.open(nt.REF) as src:
        for k, m in S.items():
            cell = []
            for la, lo in ((m.lat_dd_b, m.lon_dd_b), (m.lat_dd_e, m.lon_dd_e)):
                xs, ys = crs_transform('EPSG:4326', src.crs, list(lo), list(la))
                r, c = rasterio.transform.rowcol(src.transform, xs, ys)
                cell.append(np.asarray(r) * 100000 + np.asarray(c))
            S[k] = m.assign(same_cell=cell[0] == cell[1])
    allb = pd.concat(list(S.values()))
    sites = allb[['lat_dd_b', 'lon_dd_b']].drop_duplicates().reset_index(drop=True)
    Ls = ncf.annulus_land(sites.lat_dd_b.values, sites.lon_dd_b.values, M)
    key = {(a, b): k for k, (a, b) in enumerate(zip(sites.lat_dd_b, sites.lon_dd_b))}
    Lrow = lambda m: Ls[[key[(a, b)] for a, b in zip(m.lat_dd_b, m.lon_dd_b)]]
    P(f'{len(sites)} banding sites, annulus land done ({time.time() - t0:.0f}s); NBOOT {NBOOT}')
    for k, m in S.items():
        S[k].to_csv(f'{OUT}/pairs_{k[0]}_{k[1][0]}{k[1][1]}.csv', index=False)

    REG = [('West (< 100 W)', lambda lo: lo < -100), ('Plains (100-95 W)', lambda lo: (lo >= -100) & (lo < -95)),
           ('East (east of 95 W)', lambda lo: lo >= -95), ('East (>= 80 W)', lambda lo: lo >= -80)]

    # ---------------- A. samples and stay shares
    P('\n== A. SAMPLES AND STAY SHARES (stay = same 10-min block | same 54-km model cell | d < 1 km); movers = d >= 1 km')
    rows = []
    for (age, w), m in S.items():
        for rg, sel in REG:
            x = m[sel(m.lon_dd_b)]
            mv = x.d[x.d >= 1]
            lv = x.d[~x.same_cell]
            row = dict(age=age, window=f'{w[0]}-{w[1]}', region=rg, n=len(x), stay_block=x.same_block.mean(), stay_cell=x.same_cell.mean(),
                       d_lt1=(x.d < 1).mean(), movers=len(mv), mover_mean=mv.mean() if len(mv) else np.nan,
                       mover_median=mv.median() if len(mv) else np.nan, mover_q90=mv.quantile(.9) if len(mv) else np.nan,
                       mover_max=mv.max() if len(mv) else np.nan, leave_cell=(~x.same_cell).mean(),
                       leaver_mean=lv.mean() if len(lv) else np.nan, n_leavers=len(lv),
                       gt155=(x.d > nt.S1).mean(), gt483=(x.d > nt.S2).mean())
            rows.append(row)
            P(f'  {age} {row["window"]} {rg}: n {row["n"]}, stay block {row["stay_block"]:.3f} / cell {row["stay_cell"]:.3f} / <1 km {row["d_lt1"]:.3f}; '
              f'movers {row["movers"]} mean {row["mover_mean"]:.1f} median {row["mover_median"]:.1f} q90 {row["mover_q90"]:.0f} max {row["mover_max"]:.0f}; '
              f'cell leavers {row["n_leavers"]} ({row["leave_cell"]:.3f}) mean {row["leaver_mean"]:.0f}; all > 155 / 483 {row["gt155"]:.3f} / {row["gt483"]:.3f}')
    pd.DataFrame(rows).to_csv(f'{OUT}/samples.csv', index=False, float_format='%.5g')
    # adults by banding era (for the model era comparison)
    P('  adults May-Jul / Apr-Jul by banding era (cell stay share, n):')
    for w in (W57, W47):
        m = S[('adult', w)]
        for rg, sel in REG[:3]:
            x = m[sel(m.lon_dd_b)]
            parts = []
            for lo, hi in ((1902, 1965), (1966, 1993), (1994, 2009), (2010, 2025)):
                y = x[(x.event_year_b >= lo) & (x.event_year_b <= hi)]
                parts.append(f'{lo}-{hi}: {y.same_cell.mean():.2f} (n {len(y)})' if len(y) else f'{lo}-{hi}: - (0)')
            P(f'    {w} {rg}: ' + '; '.join(parts))

    # ---------------- B. full Weibull fits
    P('\n== B. FULL WEIBULL (a, b free), land-annulus corrected, movers d >= 1 km; mean = 1-D mover mean; 90% profile; boot 5-95%')
    fits = {}
    for (age, w), m in S.items():
        for rg, sel in (REG[0], REG[2], REG[3]):
            x = m[sel(m.lon_dd_b) & (m.d >= 1)]
            D = ncf.Data(x.d.values, Lrow(x))
            f = fit_free(D)
            pr = profile(D, f)
            bt = boot(D)
            ffix = fit_fixed(D, .468 if age == 'juv' else .859)
            r = dict(age=age, window=f'{w[0]}-{w[1]}', region=rg, n_movers=D.n, a=f['a'], b=f['b'], mean=f['mean'], nll=f['nll'],
                     a_at_bound=f['a_at_bound'], lo=pr['lo'], hi=pr['hi'], a_at_lo=pr['a_lo'], a_at_hi=pr['a_hi'],
                     boot_mean_5=np.percentile(bt[:, 0], 5), boot_mean_95=np.percentile(bt[:, 0], 95),
                     boot_a_5=np.percentile(bt[:, 1], 5), boot_a_95=np.percentile(bt[:, 1], 95), boot_a_med=np.median(bt[:, 1]),
                     fixed_a=ffix['a'], fixed_mean=ffix['mean'], lrt_free_vs_fixed=2 * (ffix['nll'] - f['nll']))
            # a among bootstrap draws whose mean is near the profile upper bound (within 10%)
            near = np.abs(bt[:, 0] / r['hi'] - 1) < .1 if np.isfinite(r['hi']) else np.zeros(len(bt), bool)
            r['boot_a_near_hi'] = float(np.median(bt[near, 1])) if near.sum() >= 5 else np.nan
            r['boot_n_near_hi'] = int(near.sum())
            r['unstable'] = bool(f['a_at_bound'] or (r['boot_a_95'] / max(r['boot_a_5'], 1e-9) > 3.0) or not np.isfinite(r['hi']))
            fits[(age, w, rg)] = r
            np.save(f'{OUT}/boot_{age}_{w[0]}{w[1]}_{rg.split()[0]}{"80" if "80" in rg else ""}.npy', bt)
            P(f'  {age} {r["window"]} {rg}: movers {D.n} | a {r["a"]:.3f} b {r["b"]:.2f} mean {r["mean"]:.1f} [90% {r["lo"]:.1f}, {r["hi"]:.1f}] '
              f'(profile a at lo/hi {r["a_at_lo"]:.3f}/{r["a_at_hi"]:.3f}) | boot mean [{r["boot_mean_5"]:.1f}, {r["boot_mean_95"]:.1f}] '
              f'a [{r["boot_a_5"]:.2f}, {r["boot_a_95"]:.2f}] (a near hi {r["boot_a_near_hi"]:.2f}, n {r["boot_n_near_hi"]}) | '
              f'fixed a {r["fixed_a"]} mean {r["fixed_mean"]:.1f}, LRT free {r["lrt_free_vs_fixed"]:.2f} | unstable {r["unstable"]} ({time.time() - t0:.0f}s)')
    pd.DataFrame(list(fits.values())).to_csv(f'{OUT}/weibull_full.csv', index=False, float_format='%.5g')

    # ---------------- C. kernel choice (user: upper profile bound; profile a); West fallback
    P('\n== C. CHOSEN KERNELS (mover mean at the upper 90% profile bound; (a, b) = profile point); model translation (_vlF replica)')
    chosen = {}
    for w in (W57, W47):
        for age in ('juv', 'adult'):
            east = fits[(age, w, 'East (east of 95 W)')]
            for rg in ('West (< 100 W)', 'East (east of 95 W)', 'East (>= 80 W)'):
                r = fits[(age, w, rg)]
                rule = 'profile upper bound, profile a'
                if r['unstable'] and rg.startswith('West'):
                    a_use = east['a_at_hi'] if np.isfinite(east['a_at_hi']) else east['a']
                    x = S[(age, w)]; x = x[(x.lon_dd_b < -100) & (x.d >= 1)]
                    D = ncf.Data(x.d.values, Lrow(x))
                    ff = fit_fixed(D, a_use); pr = profile(D, ff, a_fixed=a_use)
                    mean_hi, a_hi = pr['hi'], a_use
                    rule = f'WEST FALLBACK: East shape a {a_use:.3f}, b fitted (fixed-shape mean {ff["mean"]:.1f} [{pr["lo"]:.1f}, {pr["hi"]:.1f}])'
                else:
                    mean_hi, a_hi = r['hi'], r['a_at_hi']
                b_hi = float(ncf.b_of_mean(mean_hi, a_hi))
                k0, lvm = k0_leaver(a_hi, b_hi)
                c = dict(age=age, window=f'{w[0]}-{w[1]}', region=rg, rule=rule, mean=mean_hi, a=a_hi, b=b_hi, k0_replica=k0, leaver_mean=lvm,
                         fitted_mean=r['mean'], fitted_a=r['a'], boot_mean_95=r['boot_mean_95'],
                         alt_fitted_a_at_mean_hi_b=float(ncf.b_of_mean(mean_hi, r['a'])))
                if age == 'juv' and rg.startswith('West'):
                    c['nu_rule'] = 1 - .145 / (1 - k0)
                chosen[f'{age}_{w[0]}{w[1]}_{rg.split()[0]}{"80" if "80" in rg else ""}'] = c
                P(f'  {age} {c["window"]} {rg}: mean {mean_hi:.1f} km, a {a_hi:.3f}, b {b_hi:.3f} | {rule} | replica own-cell k0 {k0:.3f}, '
                  f'cell-leaver mean {lvm:.0f} km' + (f' | nu = 1 - .145/(1 - k0) = {c["nu_rule"]:.3f}' if 'nu_rule' in c else ''))
    json.dump(chosen, open(f'{OUT}/chosen_kernels.json', 'w'), indent=1)
    k0_200, _ = k0_leaver(.468, 24.937)
    P(f'  check: J200 replica k0 {k0_200:.3f} (stored master .210) -> nu rule {1 - .145 / (1 - k0_200):.4f} (pinned .818)')

    # ---------------- D. task 1b: V&L procedure on adult seasonal records
    P('\n== D. V&L PROCEDURE ON ADULT BREEDING-SEASON RECORDS (movers d >= 1 km; raw analytic and land-corrected)')
    for w in (W57, W47):
        for rg, sel in (('all', lambda lo: lo > -999),) + tuple(REG[i] for i in (0, 2, 3)):
            x = S[('adult', w)]; x = x[sel(x.lon_dd_b) & (x.d >= 1)]
            DL, DR = ncf.Data(x.d.values, Lrow(x)), ncf.Data(x.d.values, None)
            out = []
            for lab, Dx, an in (('raw', DR, True), ('land', DL, False)):
                fr = ncf.fit(Dx, 'free', None, analytic=an); fx = ncf.fit(Dx, 'fixed', None, analytic=an,
                                                                        starts=[[np.log(m)] for m in (10, 40, 120)])
                # fixed .859 (V&L adult shape) via spec 'free' with log a pinned
                nl859 = lambda lm: ncf.nll(Dx, [(1.0, .859, ncf.b_of_mean(np.exp(lm), .859))], None, an)
                r859 = minimize_scalar(nl859, bounds=(np.log(.5), np.log(5000)), method='bounded')
                out.append(f'{lab}: free a {fr["a"]:.3f} mean {fr["mean"]:.1f}; a .859 mean {np.exp(r859.x):.1f}; a .468 mean {fx["mean"]:.1f}')
            P(f'  {w} {rg}: movers {len(x)} | ' + ' | '.join(out))
    P(f'\ndone {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
