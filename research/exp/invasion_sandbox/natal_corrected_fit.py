"""House Finch juvenile (natal) dispersal kernel from BBL, corrected for land geometry and distance-dependent reporting.

Extends natal_vl_refit.py (Veit & Lewis's 1-D modified Weibull on movers). For a record banded at site i with observed
mover distance d (>= 1 km):

    g_i(d) = w(d) L_i(d) rho(d) / Z_i,     Z_i = int_1^DMAX w(x) L_i(x) rho(x) dx   (trapezoid on the radial grid)

  w(d)   = 1-D modified Weibull density a / (b G(1/a)) exp(-(d/b)^a)   (V&L; mean b G(2/a) / G(1/a)); mixtures allowed
  L_i(d) = land share of the annulus at distance d around the banding site: Natural Earth 10 m land minus 50 m lakes,
           rasterised at 0.05 deg, sampled on 360 bearings (great-circle destinations); off-raster = water
  rho(d) = reporting relative to the banding site. Two forms:
     'nl'   natal_lik.py's (1 + d/54)^-gamma (continuous; 'step' variant rho = 1 below 27 km), gamma from ADULT movers with
            their own Weibull scale (the requested design). Diagnostic: it is not identified (adult scale -> infinity).
     'chan' encounter-channel form: rho(d) = (1 - p0) + p0 (1 + d/54)^-gR. Encounters are station re-traps by banders
            (how_obtained 66 / 89 / 99) or other reports (mostly public dead finds, how 00 / 12 / 13). Assumption: the
            public channel's reporting does not depend on the distance from the banding site; the re-trap channel decays as
            natal_lik's power law. Then logit P(retrap | d) = alpha - gR log(1 + d/54) (logistic regression on all
            Apr-Jul re-encounters of both ages, stays included), p0 = expit(alpha) = re-trap share at the banding site.
            Ceiling: rho(inf) = 1 - p0 (the public channel alone).

Model kernel translation: the model's juvenile kernel is the same 1-D Weibull (a .468), so a fitted 1-D mean is the kernel's
continuous mean. Mean among 54-km cell leavers: the _vlF build replicated (area density exp(-(r/b)^a)/r, cell_integrated
tent with 31 sub-samples, 133 x 223 domain, normalised over the domain), validated on natal_table.py's anchors
110 -> 164, 200 -> 257, 330 -> 381 km.

Usage (WSL venv, CPU): NBOOT=400 taskset -c 8-23 python natal_corrected_fit.py [OUT_DIR]
"""
import os, sys, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize, brentq, minimize_scalar
from scipy.special import gammaln, gammaincc, expit
from scipy.stats import chi2

sys.path.insert(0, '/mnt/c/Dev/houfin-range-model/research/exp/invasion_sandbox')
import natal_table as nt

CSV = nt.CSV
LAND = '/home/breallis/houfin/scratch/houfin/data/land_source/ne_10m_land.shp'
LAKES = '/mnt/e/Datasets/reference/naturalearth_dl/ne_50m_lakes/ne_50m_lakes.shp'
OUT = sys.argv[1] if len(sys.argv) > 1 else '/mnt/e/Datasets/houfin/grid54/sandbox/NATAL_CORRECTED'
A0 = .468
D0 = 54.0
DMIN, DMAX = 1.0, 5000.0
MCAP = 2e4                                                        # cap on a fitted mean (km): divergence flag
RES, LON0, LAT0, NLON, NLAT = .05, -180.0, 85.0, 3400, 1900      # raster: lon -180..-10, lat -10..85
JUV, ADULT = ('2', '4'), ('1', '5', '6', '8')
RETRAP = ('66', '89', '99')
S1, S2 = nt.S1, nt.S2
Z90 = chi2.ppf(.90, 1) / 2                                        # 1.353 nats
NBOOT = int(os.environ.get('NBOOT', 400))
RNG = np.random.default_rng(20261111)

# ---------------------------------------------------------------- radial grid + trapezoid weights
R = np.concatenate([np.arange(1.0, 100.0, 1.0), np.arange(100.0, DMAX + 1e-9, 5.0)])
TW = np.zeros_like(R); dR = np.diff(R); TW[:-1] += dR / 2; TW[1:] += dR / 2


# ---------------------------------------------------------------- land raster + annulus land share
def land_raster(cache=None):
    cache = cache or f'{OUT}/land_005deg.npy'
    if os.path.exists(cache):
        return np.load(cache)
    import geopandas as gpd, rasterio.features
    from rasterio.transform import from_origin
    tr = from_origin(LON0, LAT0, RES, RES)
    land = gpd.read_file(LAND).cx[-180:-10, -10:85]
    m = rasterio.features.rasterize(((g, 1) for g in land.geometry), out_shape=(NLAT, NLON), transform=tr, dtype='uint8')
    lakes = gpd.read_file(LAKES).cx[-180:-10, -10:85]
    lk = rasterio.features.rasterize(((g, 1) for g in lakes.geometry), out_shape=(NLAT, NLON), transform=tr, dtype='uint8')
    m = np.where(lk > 0, 0, m).astype(np.uint8)
    np.save(cache, m)
    return m


def annulus_land(lat, lon, M, nbear=360):
    """(n_sites, len(R)) land share of the circle of radius R around each site (great-circle destinations)."""
    th = np.radians(np.arange(nbear) * 360.0 / nbear)
    dl = R / 6371.0
    out = np.zeros((len(lat), len(R)))
    for k, (la, lo) in enumerate(zip(np.radians(lat), np.radians(lon))):
        s2 = np.sin(la) * np.cos(dl)[:, None] + np.cos(la) * np.sin(dl)[:, None] * np.cos(th)[None, :]
        la2 = np.arcsin(np.clip(s2, -1, 1))
        lo2 = lo + np.arctan2(np.sin(th)[None, :] * np.sin(dl)[:, None] * np.cos(la), np.cos(dl)[:, None] - np.sin(la) * s2)
        la2, lo2 = np.degrees(la2), (np.degrees(lo2) + 180.0) % 360.0 - 180.0
        r = np.floor((LAT0 - la2) / RES).astype(int); c = np.floor((lo2 - LON0) / RES).astype(int)
        ok = (r >= 0) & (r < NLAT) & (c >= 0) & (c < NLON)
        v = np.zeros(r.shape); v[ok] = M[r[ok], c[ok]]
        out[k] = v.mean(1)
    return out


# ---------------------------------------------------------------- records
def load_full():
    cols = ['band', 'event_type', 'event_date', 'event_month', 'event_year', 'iso_subdivision', 'lat_dd', 'lon_dd',
            'age_code', 'how_obtained_code', 'who_obtained_code', 'present_condition', 'coordinates_precision_code',
            'bird_status', 'extra_info_code', 'band_status_code', 'reporting_method']
    df = pd.read_csv(CSV, usecols=cols, dtype=str)
    for c in ('event_month', 'event_year', 'lat_dd', 'lon_dd'):
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df.dropna(subset=['event_month', 'event_year', 'lat_dd', 'lon_dd'])


def pairs(df, ages, band_months, enc_months):
    """natal_lik.read_pairs filter: banding of `ages` in band_months; FIRST encounter in enc_months of a later year; 98 out."""
    B = df[(df.event_type == 'B') & df.age_code.isin(list(ages)) & df.event_month.between(*band_months)]
    E = df[(df.event_type == 'E') & df.event_month.between(*enc_months) & (df.how_obtained_code.fillna('') != '98')]
    m = B.merge(E, on='band', suffixes=('_b', '_e'))
    m = m[m.event_year_e > m.event_year_b].sort_values(['event_year_e', 'event_month_e']).drop_duplicates('band', keep='first')
    m = m.assign(d=nt.hav(m.lat_dd_b, m.lon_dd_b, m.lat_dd_e, m.lon_dd_e))
    blk = lambda la, lo: np.floor(la * 6).astype(int) * 100000 + np.floor(lo * 6).astype(int)
    m = m.assign(same_block=blk(m.lat_dd_b, m.lon_dd_b) == blk(m.lat_dd_e, m.lon_dd_e),
                 retrap=m.how_obtained_code_e.isin(RETRAP))
    return m.reset_index(drop=True)


REGIONS = [('East (>= 80 W)', lambda lo: lo >= -80), ('central-East (95-80 W)', lambda lo: (lo < -80) & (lo >= -95)),
           ('all east of 95 W', lambda lo: lo >= -95), ('all regions', lambda lo: lo > -999)]


# ---------------------------------------------------------------- densities
def logw(d, a, b):
    return np.log(a) - np.log(b) - gammaln(1 / a) - (d / b) ** a


def wmean(a, b):
    return b * np.exp(gammaln(2 / a) - gammaln(1 / a))


def b_of_mean(mu, a):
    return mu * np.exp(gammaln(1 / a) - gammaln(2 / a))


def logrho(d, rep):
    """rep: None (no reporting decay) | ('nl', gamma) | ('step', gamma) | ('chan', p0, gR)."""
    if rep is None:
        return np.zeros_like(np.asarray(d, float))
    if rep[0] == 'nl':
        return -rep[1] * np.log1p(d / D0)
    if rep[0] == 'step':
        return np.where(d < D0 / 2, 0.0, -rep[1] * np.log1p(d / D0))
    if rep[0] == 'chan':
        p0, gR = rep[1], rep[2]
        return np.log((1 - p0) + p0 * (1 + d / D0) ** (-gR))
    raise ValueError(rep)


def rho_ratio(d, rep):
    return float(np.exp(logrho(np.array([d]), rep) - logrho(np.array([0.0]), rep))[0])


class Data:
    """Movers of one sample: distances d, annulus land rows Lr (n, len(R)) or None (raw)."""
    def __init__(self, d, Lr):
        self.d = np.asarray(d, float); self.Lr = Lr; self.n = len(self.d)

    def sub(self, idx):
        return Data(self.d[idx], None if self.Lr is None else self.Lr[idx])


def comp_logw(d, comps):
    return np.logaddexp.reduce([np.log(max(p, 1e-300)) + logw(d, a, b) for p, a, b in comps], axis=0)


def nll(D, comps, rep=None, analytic=False):
    """Negative log-likelihood of movers (analytic: raw V&L form, no truncation, no land / reporting)."""
    lw = comp_logw(D.d, comps)
    if analytic:
        return -np.sum(lw)
    wR = np.exp(comp_logw(R, comps) + logrho(R, rep)) * TW
    Z = D.Lr @ wR if D.Lr is not None else np.full(D.n, wR.sum())
    return -np.sum(lw + logrho(D.d, rep) - np.log(np.maximum(Z, 1e-300)))


# ---------------------------------------------------------------- model specs: theta -> comps
def spec(kind):
    lm = lambda t: np.exp(min(t, np.log(MCAP)))
    if kind == 'fixed':           # Weibull a .468; theta = [log mean]
        return 1, lambda t: [(1.0, A0, b_of_mean(lm(t[0]), A0))]
    if kind == 'free':            # theta = [log mean, log a]
        return 2, lambda t: [(1.0, np.exp(np.clip(t[1], -3, 2)), b_of_mean(lm(t[0]), np.exp(np.clip(t[1], -3, 2))))]
    if kind == 'mixW':            # two Weibulls sharing a .468: theta = [log b1, log(b2 - b1), logit pi_long]
        def f(t):
            b1 = np.exp(t[0]); b2 = b1 + np.exp(min(t[1], 12)); p = expit(t[2])
            return [(1 - p, A0, b1), (p, A0, b2)]
        return 3, f
    if kind == 'expW':            # exponential (short) + Weibull a .468 (long): theta = [log b_exp, log b_w, logit pi_long]
        def f(t):
            p = expit(t[2])
            return [(1 - p, 1.0, np.exp(t[0])), (p, A0, np.exp(min(t[1], 12)))]
        return 3, f
    raise ValueError(kind)


def mix_mean(comps):
    return sum(p * wmean(a, b) for p, a, b in comps)


def mix_sf(x, comps):
    return sum(p * gammaincc(1 / a, (x / b) ** a) for p, a, b in comps)


def fit(D, kind='fixed', rep=None, analytic=False, starts=None):
    k, f = spec(kind)
    md = np.median(D.d)
    if starts is None:
        starts = {'fixed': [[np.log(m)] for m in (60, 120, 250)],
                  'free': [[np.log(m), np.log(a)] for m in (80, 150) for a in (.35, .5, .8)],
                  'mixW': [[np.log(b1), np.log(b2), lp] for b1 in (md / 4, md) for b2 in (50, 300) for lp in (-3, -1)],
                  'expW': [[np.log(b1), np.log(b2), lp] for b1 in (md / 2, md * 2) for b2 in (30, 200) for lp in (-2, 0)]}[kind]
    best = None
    for s in starts:
        r = minimize(lambda t: nll(D, f(t), rep, analytic), s, method='Nelder-Mead',
                     options=dict(xatol=1e-7, fatol=1e-9, maxiter=8000, maxfev=8000))
        if best is None or r.fun < best.fun:
            best = r
    c = f(best.x)
    mu = mix_mean(c)
    return dict(theta=best.x, nll=best.fun, comps=c, mean=mu, gt483=mix_sf(S2, c), gt700=mix_sf(700, c), k=k,
                a=c[0][1] if kind in ('fixed', 'free') else A0, capped=mu >= .999 * MCAP)


def profile_mean(D, kind, rep=None, analytic=False, f0=None):
    """90% profile interval for the mean (kind fixed: 1-D in log mean; free: maximise over log a)."""
    f0 = f0 or fit(D, kind, rep, analytic)
    if f0['capped']:
        return [np.nan, np.nan]
    lm0 = np.log(f0['mean'])
    if kind == 'fixed':
        prof = lambda lm: nll(D, spec('fixed')[1]([lm]), rep, analytic)
    else:
        def prof(lm):
            r = minimize_scalar(lambda la: nll(D, spec('free')[1]([lm, la]), rep, analytic),
                                bounds=(-3, 2), method='bounded', options=dict(xatol=1e-6))
            return r.fun
    base = min(f0['nll'], prof(lm0))
    g = lambda lm: prof(lm) - base - Z90
    out = []
    for sgn in (-1, 1):
        lo, found = lm0, np.nan
        for step in (.1, .2, .4, .8, 1.6, 3.2):
            x = lm0 + sgn * step
            if sgn > 0 and x > np.log(MCAP):
                break
            try:
                if g(x) > 0:
                    found = np.exp(brentq(g, min(lo, x), max(lo, x), xtol=1e-6)); break
            except ValueError:
                break
            lo = x
        out.append(found)
    return out


def boot_ci(D, rep_draws, kind='fixed'):
    """Bootstrap mean: resample movers, pair each with a reporting draw."""
    f0 = fit(D, kind, rep_draws[0])
    out = []
    for rep in rep_draws:
        ij = RNG.integers(0, D.n, D.n)
        out.append(fit(D.sub(ij), kind, rep, starts=[[np.log(min(f0['mean'], 5000))], [np.log(100)]])['mean'])
    return np.percentile(out, [5, 95]), np.mean(np.array(out) >= .999 * MCAP)


def _boot_mix_one(args):
    D, rep, theta0, seed = args
    rng = np.random.default_rng(seed)
    Db = D.sub(rng.integers(0, D.n, D.n))
    md = np.median(Db.d)
    st = [list(theta0), [np.log(md / 2), np.log(200), -2], [np.log(md), np.log(400), -1]]
    return fit(Db, 'expW', rep, starts=st)['mean']


def boot_mix(D, rep, rep_draws, f0, procs=16):
    """400-sample bootstrap of the exponential + Weibull mixture mean (movers resampled; reporting draws paired)."""
    from multiprocessing import Pool
    args = [(D, rep_draws[i % len(rep_draws)], f0['theta'], 1000 + i) for i in range(NBOOT)]
    with Pool(procs) as pool:
        out = pool.map(_boot_mix_one, args)
    return np.percentile(out, [5, 95])


# ---------------------------------------------------------------- reporting (a) natal_lik gamma from adult distance shape
def adult_gamma_profile(DA, form='nl', kind='fixed', grid=np.round(np.arange(-.5, 4.0001, .05), 3)):
    """Profile over gamma with the adult mover mean (and shape if free) maximised; returns grid, profile, best."""
    k, f = spec(kind)

    def prof(g):
        best = None
        for s in ([[np.log(m)] for m in (5, 20, 80, 1000)] if kind == 'fixed'
                  else [[np.log(m), np.log(a)] for m in (10, 40, 1000) for a in (.3, .6)]):
            r = minimize(lambda t: nll(DA, f(t), (form, g)), s, method='Nelder-Mead',
                         options=dict(xatol=1e-7, fatol=1e-9, maxiter=4000))
            best = r if best is None or r.fun < best.fun else best
        return best.fun, mix_mean(f(best.x)), (np.exp(best.x[1]) if kind == 'free' else A0)
    vals = [prof(g) for g in grid]
    nl = np.array([v[0] for v in vals]); i = int(np.argmin(nl))
    ok = nl - nl[i] <= Z90
    return dict(grid=grid, prof=nl - nl[i], ghat=grid[i], ci=(grid[ok].min(), grid[ok].max()), adult_mean=vals[i][1],
                adult_a=vals[i][2], adult_mean_by_g={float(g): v[1] for g, v in zip(grid, vals)}, lrt0=2 * (prof(0.0)[0] - nl[i]),
                lo_open=bool(ok[0]), hi_open=bool(ok[-1]))


# ---------------------------------------------------------------- reporting (b) encounter-channel logistic
def chan_fit(d, y):
    """logit P(retrap | d) = alpha - gR log(1 + d/54). Returns alpha, gR, profile 90% CI on gR, nll."""
    x = np.log1p(np.asarray(d) / D0); y = np.asarray(y, float)
    nl = lambda t: -np.sum(y * (t[0] - t[1] * x) - np.logaddexp(0, t[0] - t[1] * x))
    r = minimize(nl, [-1.0, 0.0], method='BFGS')
    a0, g0 = r.x

    def prof(g):
        return minimize_scalar(lambda a: nl([a, g]), bounds=(-10, 10), method='bounded').fun
    h = lambda g: prof(g) - r.fun - Z90
    ci = []
    for sgn in (-1, 1):
        x0, found = g0, np.nan
        for step in (.1, .25, .5, 1, 2, 4):
            xx = g0 + sgn * step
            if h(xx) > 0:
                found = brentq(h, min(x0, xx), max(x0, xx), xtol=1e-5); break
            x0 = xx
        ci.append(found)
    return dict(alpha=a0, gR=g0, ci=ci, nll=r.fun, p0=expit(a0))


# ---------------------------------------------------------------- model-grid translation: mean among 54-km cell leavers
def leaver_mean(mu, a=A0):
    den, num = leaver_stats(a, b_of_mean(mu, a))
    return num / den


def mix_leaver(comps):
    """Mean among cell leavers of a mixture kernel (each component built as the _vlF master, normalised over the domain;
    the own-cell singular sub-point is dropped, so leaver shares are approximate)."""
    st = [(p, leaver_stats(a, b)) for p, a, b in comps if p > 1e-6 and b < 1e5]
    return sum(p * s[1] for p, s in st) / sum(p * s[0] for p, s in st)


def leaver_stats(a, b, Ly=133, Lx=223, S=31, cell=54.0):
    """Replica of the _vlF juvenile master: area density exp(-(r/b)^a)/r, cell_integrated tent (S sub-samples per axis),
    domain Ly x Lx (no wrap, renormalised). Returns (mass off the own cell, sum of mass x cell-centre distance off it)."""
    x = np.concatenate([np.arange(Lx // 2 + 1), -np.arange(Lx // 2, 0, -1)]).astype(float)
    y = np.concatenate([np.arange(Ly // 2 + 1), -np.arange(Ly // 2, 0, -1)]).astype(float)
    ks = np.arange(-(S - 1), S); sub = ks / S; wts = (S - np.abs(ks)) / float(S * S)
    K = np.zeros((Ly, Lx))
    for oy, wy in zip(sub, wts):
        dy2 = (y + oy)[:, None, None] ** 2
        r = np.sqrt(dy2 + (x[None, :, None] + sub[None, None, :]) ** 2) * cell          # (Ly, Lx, 2S-1)
        dens = np.exp(-(r / b) ** a) / np.maximum(r, 1e-9)
        dens = np.where(r < 1e-9, 0.0, dens)
        K += wy * (dens * wts[None, None, :]).sum(-1)
    rc = np.sqrt(y[:, None] ** 2 + x[None, :] ** 2) * cell
    mv = rc > 0
    K = K / K.sum()
    return K[mv].sum(), (K[mv] * rc[mv]).sum()


# ---------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    log = open(f'{OUT}/report.txt', 'w')

    def P(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()

    M = land_raster()
    P(f'land raster {M.shape}, land share {M.mean():.3f} ({time.time() - t0:.0f}s); NBOOT {NBOOT}')
    df = load_full()
    W47, W57 = (4, 7), (5, 7)
    J = {w: pairs(df, JUV, (4, 9), w) for w in (W47, W57)}
    AD = {w: pairs(df, ADULT, (4, 7), w) for w in (W47, W57)}
    allb = pd.concat([J[W47], J[W57], AD[W47], AD[W57]])
    sites = allb[['lat_dd_b', 'lon_dd_b']].drop_duplicates().reset_index(drop=True)
    Ls = annulus_land(sites.lat_dd_b.values, sites.lon_dd_b.values, M)
    key = {(a, b): k for k, (a, b) in enumerate(zip(sites.lat_dd_b, sites.lon_dd_b))}
    Lrow = lambda m: Ls[[key[(a, b)] for a, b in zip(m.lat_dd_b, m.lon_dd_b)]]
    P(f'{len(sites)} banding sites; annulus land computed ({time.time() - t0:.0f}s)')
    for nm, lat, lon in (('Long Island NY', 40.75, -73.42), ('Ithaca NY', 42.42, -76.58), ('St Louis MO', 38.6, -90.2)):
        l = annulus_land([lat], [lon], M)[0]
        P(f'  check L(d) at {nm}: ' + ', '.join(f'{d:.0f}:{l[np.searchsorted(R, d)]:.2f}' for d in (10, 50, 155, 483, 700, 1500)))

    def movers(m, public_only=False):
        mv = m[(m.d >= DMIN) & (~m.retrap if public_only else True)]
        return Data(mv.d.values, Lrow(mv)), Data(mv.d.values, None)

    # ---------------- A. samples, April encounters, West stay share
    P('\n== A. SAMPLES (first encounter in window; movers = d >= 1 km)')
    for w in (W47, W57):
        for nm, sel in REGIONS + [('West (< 100 W)', lambda lo: lo < -100), ('Plains (100-95 W)', lambda lo: (lo < -95) & (lo >= -100))]:
            m = J[w][sel(J[w].lon_dd_b)]
            P(f'  juv {w} {nm}: n {len(m)}, movers {int((m.d >= 1).sum())}, April encounters {int((m.event_month_e == 4).sum())}'
              f' (April movers {int(((m.event_month_e == 4) & (m.d >= 1)).sum())}, April > 483 km {int(((m.event_month_e == 4) & (m.d > S2)).sum())})'
              f', same 10-min block {m.same_block.mean():.2f}, d < 1 km {(m.d < 1).mean():.2f}')
        P(f'  adults {w}: n {len(AD[w])}, movers {int((AD[w].d >= 1).sum())}, April encounters {int((AD[w].event_month_e == 4).sum())}, '
          f'same block {AD[w].same_block.mean():.2f}, mover median {AD[w].d[AD[w].d >= 1].median():.1f} km, max {AD[w].d.max():.0f}')
    nat = nt.pairs(nt.load())
    for w in (W47, W57):
        wst = J[w][J[w].lon_dd_b < -100]
        extra = ''
        if w == W47:
            wc = nat[nat.lon_dd_b < -100]
            extra = f', same 54-km cell {wc.same_cell.mean():.3f}'
        P(f'  WEST natal {w}: n {len(wst)}, stay (same 10-min block) {wst.same_block.mean():.3f}, d < 1 km {(wst.d < 1).mean():.3f}'
          f'{extra}, movers {int((wst.d >= 1).sum())}, mover median {wst.d[wst.d >= 1].median():.1f} km, max {wst.d.max():.0f} km')

    # ---------------- B. leaver-mean translation (validated against the stored stacks)
    mus = np.array([40, 60, 80, 100, 110, 120, 140, 160, 180, 200, 230, 260, 300, 330, 380, 450, 550, 700, 1000])
    lv = np.array([leaver_mean(m) for m in mus])
    leav = lambda mu: float(np.interp(mu, mus, lv)) if (mu is not None and np.isfinite(mu) and mu < 1000) else np.nan
    P('\n== B. continuous mean -> mean among 54-km cell leavers (_vlF replica): ' +
      ', '.join(f'{m}->{v:.0f}' for m, v in zip(mus, lv)) + '   (stored-stack anchors 110->164, 200->257, 330->381)')
    P(f'  ({time.time() - t0:.0f}s)')

    # ---------------- C. reporting
    P('\n== C1. natal_lik reporting gamma from ADULT mover distances (adult Weibull scale free), land-corrected')
    DA47, DA47raw = movers(AD[W47])
    C1 = {}
    for lab, D_, form, kind in (('Apr-Jul, a .468, continuous rho', DA47, 'nl', 'fixed'),
                                ('Apr-Jul, a .468, step rho', DA47, 'step', 'fixed'),
                                ('Apr-Jul, free adult shape', DA47, 'nl', 'free'),
                                ('Apr-Jul, a .468, no land', DA47raw, 'nl', 'fixed'),
                                ('May-Jul, a .468', movers(AD[W57])[0], 'nl', 'fixed')):
        r = adult_gamma_profile(D_, form, kind)
        C1[lab] = r
        P(f'  {lab} (n {D_.n}): gamma {r["ghat"]:.2f} [90% {r["ci"][0]:.2f}{"(grid edge)" if r["lo_open"] else ""}, '
          f'{r["ci"][1]:.2f}{"(grid edge)" if r["hi_open"] else ""}]; LRT vs 0 {r["lrt0"]:.2f}; adult mover mean at gamma hat '
          f'{r["adult_mean"]:.3g} km (a {r["adult_a"]:.3g}); adult mean at gamma 0 / .5 / 1 / 2: '
          + ' / '.join(f'{r["adult_mean_by_g"].get(g, np.nan):.3g}' for g in (0.0, 0.5, 1.0, 2.0)))
    amE = AD[W47][(AD[W47].lon_dd_b >= -95) & (AD[W47].d >= 1)]
    r = adult_gamma_profile(Data(amE.d.values, Lrow(amE)))
    P(f'  adults east of 95 W only (n {len(amE)}): gamma {r["ghat"]:.2f} [{r["ci"][0]:.2f}, {r["ci"][1]:.2f}], adult mean {r["adult_mean"]:.3g}')
    g1 = C1['Apr-Jul, a .468, continuous rho']
    np.savez(f'{OUT}/gamma_profile_adult.npz', grid=g1['grid'], prof=g1['prof'])
    for g in (g1['ghat'], g1['ci'][0], g1['ci'][1]):
        P(f'  natal_lik rho ratio at gamma {g:.2f}: 155 km {rho_ratio(155, ("nl", g)):.3f}, 483 km {rho_ratio(483, ("nl", g)):.3f}, '
          f'700 km {rho_ratio(700, ("nl", g)):.3f}')

    P('\n== C2. encounter-channel reporting: logit P(station re-trap | d) = alpha - gR log(1 + d/54)')
    enc = pd.concat([J[W47].assign(age='juv'), AD[W47].assign(age='adult')])
    bands = [0, 1, 54, 155, 483, 1e5]
    for age in ('juv', 'adult', 'both'):
        e = enc if age == 'both' else enc[enc.age == age]
        ct = pd.crosstab(pd.cut(e.d, [-1] + bands[1:]), e.retrap)
        P(f'  {age}: re-trap share by distance ' + ', '.join(f'{iv}: {int(r_[True]) if True in r_ else 0}/{int(r_.sum())}'
                                                            for iv, r_ in ct.iterrows()))
    CF = {}
    for lab, e in (('both ages Apr-Jul', enc), ('juveniles Apr-Jul', enc[enc.age == 'juv']), ('adults Apr-Jul', enc[enc.age == 'adult']),
                   ('both ages May-Jul', pd.concat([J[W57], AD[W57]])), ('both ages east of 95 W', enc[enc.lon_dd_b >= -95])):
        cf = chan_fit(e.d.values, e.retrap.values)
        CF[lab] = cf
        P(f'  {lab} (n {len(e)}): p0 (re-trap share at site) {cf["p0"]:.3f}, gR {cf["gR"]:.3f} [90% {cf["ci"][0]:.3f}, {cf["ci"][1]:.3f}]')
    cf = CF['both ages Apr-Jul']
    REP = ('chan', cf['p0'], cf['gR'])
    REPS = {'hat': REP}
    for nm, gR in (('gR lo', cf['ci'][0]), ('gR hi', cf['ci'][1]), ('re-trap channel lost off site (gR inf)', 60.0)):
        REPS[nm] = ('chan', cf['p0'], gR)
    REPS['re-trap at adult-shape gamma'] = ('chan', cf['p0'], g1['ghat'])     # re-trap channel decaying as fast as C1 says
    for nm, rp in REPS.items():
        geq = -np.log(rho_ratio(483, rp)) / np.log1p(483 / D0)
        P(f'  rho ratio ({nm}, gR {rp[2]:.2f}): 155 km {rho_ratio(155, rp):.3f}, 483 km {rho_ratio(483, rp):.3f}, 700 km {rho_ratio(700, rp):.3f}'
          f'; natal_lik-equivalent gamma at 483 km {geq:.3f}')
    # bootstrap draws of the channel fit (resample all encounters)
    rep_draws = [REP]
    for _ in range(NBOOT - 1):
        e = enc.iloc[RNG.integers(0, len(enc), len(enc))]
        c_ = chan_fit_fast(e.d.values, e.retrap.values)
        rep_draws.append(('chan', c_[0], c_[1]))
    P(f'  bootstrap channel draws: rho(483) ratio 5-95% {np.percentile([rho_ratio(483, r_) for r_ in rep_draws], [5, 95]).round(3)} '
      f'({time.time() - t0:.0f}s)')

    # ---------------- D. cumulative table
    P('\n== D. CUMULATIVE CORRECTIONS (juvenile movers d >= 1 km; Weibull a .468 unless "free"; mean = continuous kernel mean)')
    rows = []
    for rg, sel in REGIONS:
        for w in (W47, W57):
            m = J[w][sel(J[w].lon_dd_b)]
            DL, DR = movers(m)
            for lay in ('raw', 'land', 'land+rep'):
                Dx = DR if lay == 'raw' else DL
                an = lay == 'raw'
                rep = REP if lay == 'land+rep' else None
                f1 = fit(Dx, 'fixed', rep, analytic=an); ci = profile_mean(Dx, 'fixed', rep, analytic=an, f0=f1)
                f2 = fit(Dx, 'free', rep, analytic=an); ci2 = profile_mean(Dx, 'free', rep, analytic=an, f0=f2)
                row = dict(region=rg, window='Apr-Jul' if w == W47 else 'May-Jul', layer=lay, n=len(m), n_movers=Dx.n,
                           mean=f1['mean'], lo=ci[0], hi=ci[1], gt483=f1['gt483'], gt700=f1['gt700'],
                           leaver=leav(f1['mean']), leaver_lo=leav(ci[0]), leaver_hi=leav(ci[1]),
                           free_a=f2['a'], free_mean=f2['mean'], free_lo=ci2[0], free_hi=ci2[1], free_gt483=f2['gt483'],
                           lrt_free=2 * (f1['nll'] - f2['nll']), obs_gt483=(Dx.d > S2).mean(), n_gt483=int((Dx.d > S2).sum()))
                extra = ''
                if lay == 'land+rep':
                    (bl, bh), fcap = boot_ci(Dx, rep_draws)
                    row.update(boot_lo=bl, boot_hi=bh, boot_leaver_lo=leav(bl), boot_leaver_hi=leav(bh))
                    for nm in ('gR lo', 'gR hi', 're-trap channel lost off site (gR inf)', 're-trap at adult-shape gamma'):
                        row[f'mean[{nm}]'] = fit(Dx, 'fixed', REPS[nm])['mean']
                    for g in (.25, .5, 1.0):
                        f_ = fit(Dx, 'fixed', ('nl', g)); row[f'mean[nl gamma {g}]'] = f_['mean'] if not f_['capped'] else np.inf
                    f_ = fit(Dx, 'fixed', ('nl', g1['ghat'])); row['mean[adult-shape gamma]'] = f_['mean'] if not f_['capped'] else np.inf
                    DP, _ = movers(m, public_only=True)
                    fp = fit(DP, 'fixed'); cp = profile_mean(DP, 'fixed', f0=fp)
                    row.update(public_n=DP.n, public_mean=fp['mean'], public_lo=cp[0], public_hi=cp[1])
                    extra = (f' | boot [{bl:.0f}, {bh:.0f}] | re-trap lost off site {row["mean[re-trap channel lost off site (gR inf)]"]:.0f}, '
                             f're-trap at adult-shape gamma {row["mean[re-trap at adult-shape gamma]"]:.0f}, gR lo/hi '
                             f'{row["mean[gR lo]"]:.0f}/{row["mean[gR hi]"]:.0f} | natal_lik gamma .25/.5/1/adult-shape: '
                             + '/'.join(f'{row[k_]:.0f}' for k_ in ('mean[nl gamma 0.25]', 'mean[nl gamma 0.5]', 'mean[nl gamma 1.0]',
                                                                   'mean[adult-shape gamma]'))
                             + f' | public-only (+land) n {DP.n} mean {fp["mean"]:.0f} [{cp[0]:.0f}, {cp[1]:.0f}]')
                rows.append(row)
                P(f'  {rg} | {row["window"]} | {lay} | n {row["n"]} movers {row["n_movers"]} | mean {row["mean"]:.0f} [{row["lo"]:.0f}, {row["hi"]:.0f}]'
                  f' leaver {row["leaver"]:.0f} [{row["leaver_lo"]:.0f}, {row["leaver_hi"]:.0f}] | >483 {row["gt483"]:.3f} (obs {row["obs_gt483"]:.3f}, '
                  f'{row["n_gt483"]}) | free a {row["free_a"]:.2f} mean {row["free_mean"]:.0f} [{row["free_lo"]:.0f}, {row["free_hi"]:.0f}] '
                  f'LRT {row["lrt_free"]:.2f}' + extra)
            P(f'    ({time.time() - t0:.0f}s)')
    pd.DataFrame(rows).to_csv(f'{OUT}/cumulative.csv', index=False, float_format='%.5g')

    # ---------------- E. mixtures
    P('\n== E. SHAPE: single Weibull vs two-component mixtures (raw analytic; land + channel reporting)')
    mrows = []
    for rg, sel in REGIONS:
        for w in (W47, W57):
            m = J[w][sel(J[w].lon_dd_b)]
            DL, DR = movers(m)
            for lay, Dx, rep, an in (('raw', DR, None, True), ('land+rep', DL, REP, False)):
                fits = {k: fit(Dx, k, rep, analytic=an) for k in ('fixed', 'free', 'mixW', 'expW')}
                base = fits['fixed']
                for k, f in fits.items():
                    aic = 2 * f['nll'] + 2 * f['k']
                    comp = '; '.join(f'share {p:.3f} a {a:.2f} mean {wmean(a, b):.0f}' for p, a, b in f['comps'])
                    lrt = 2 * (base['nll'] - f['nll'])
                    lvm = leav(f['mean']) if k in ('fixed',) else mix_leaver(f['comps'])
                    bq = (np.nan, np.nan)
                    if k == 'expW' and lay == 'land+rep' and rg in ('East (>= 80 W)', 'all east of 95 W'):
                        bq = boot_mix(Dx, rep, rep_draws, f)
                    mrows.append(dict(region=rg, window=w, layer=lay, model=k, k=f['k'], nll=f['nll'], aic=aic,
                                      dAIC=aic - (2 * base['nll'] + 2), lrt_vs_fixed=lrt,
                                      p_naive=chi2.sf(max(lrt, 0), f['k'] - 1) if f['k'] > 1 else np.nan,
                                      mean=f['mean'], boot_lo=bq[0], boot_hi=bq[1], gt483=f['gt483'], comps=comp, leaver=lvm))
                    P(f'  {rg} | {w} | {lay} | {k}: nll {f["nll"]:.2f} dAIC {aic - (2 * base["nll"] + 2):+.2f} LRT {lrt:.2f} '
                      f'| mean {f["mean"]:.0f}' + (f' [boot {bq[0]:.0f}, {bq[1]:.0f}]' if np.isfinite(bq[0]) else '')
                      + f' (leaver {lvm:.0f}) >483 {f["gt483"]:.3f} | {comp}')
            P(f'    ({time.time() - t0:.0f}s)')
    pd.DataFrame(mrows).to_csv(f'{OUT}/mixtures.csv', index=False, float_format='%.5g')

    # ---------------- G. banding-month sensitivity (HY banded Aug-Sep may already have left the natal site)
    P('\n== G. BANDING MONTH: juveniles banded Apr-Jul vs Aug-Sep (Apr-Jul encounters; land + channel reporting)')
    for rg, sel in (REGIONS[0], REGIONS[2], REGIONS[3]):
        for lab, bm in (('banded Apr-Jul', (4, 7)), ('banded Aug-Sep', (8, 9))):
            m = J[W47][sel(J[W47].lon_dd_b) & J[W47].event_month_b.between(*bm)]
            DL, _ = movers(m)
            f1 = fit(DL, 'fixed', REP); ci = profile_mean(DL, 'fixed', REP, f0=f1); fe = fit(DL, 'expW', REP)
            P(f'  {rg} | {lab}: n {len(m)} (age local {int((m.age_code_b == "4").sum())}), movers {DL.n}, > 483 km {int((DL.d > S2).sum())}, '
              f'stay (block) {m.same_block.mean():.2f} | a .468 mean {f1["mean"]:.0f} [{ci[0]:.0f}, {ci[1]:.0f}] | expW mean {fe["mean"]:.0f} '
              f'dAIC {2 * (fe["nll"] - f1["nll"]) + 4:+.2f}')

    # ---------------- F. long records
    P('\n== F. JUVENILE RECORDS > 483 km (Apr-Jul window)')
    lr = J[W47][J[W47].d > S2].sort_values('d')
    mj = set(J[W57].band)
    reg = lambda lo: 'West' if lo < -100 else ('Plains' if lo < -95 else ('central-East' if lo < -80 else 'East'))
    out = []
    for _, r_ in lr.iterrows():
        out.append(dict(band=r_.band, d_km=round(r_.d), band_date=r_.event_date_b, age=r_.age_code_b,
                        band_loc=f'{r_.iso_subdivision_b} {r_.lat_dd_b:.2f},{r_.lon_dd_b:.2f}', enc_date=r_.event_date_e,
                        enc_loc=f'{r_.iso_subdivision_e} {r_.lat_dd_e:.2f},{r_.lon_dd_e:.2f}', enc_month=int(r_.event_month_e),
                        gap_yr=int(r_.event_year_e - r_.event_year_b), how=r_.how_obtained_code_e, who=r_.who_obtained_code_e,
                        cond=r_.present_condition_e, prec_b=r_.coordinates_precision_code_b, prec_e=r_.coordinates_precision_code_e,
                        status_b=r_.bird_status_b, extra_b=r_.extra_info_code_b, region=reg(r_.lon_dd_b),
                        dlat=round(r_.lat_dd_e - r_.lat_dd_b, 1), dlon=round(r_.lon_dd_e - r_.lon_dd_b, 1), in_MayJul=r_.band in mj))
    lt = pd.DataFrame(out)
    lt.to_csv(f'{OUT}/long_records.csv', index=False)
    pd.set_option('display.width', 300); pd.set_option('display.max_columns', 30)
    P(lt.to_string(index=False))
    E = df[df.band.isin(lr.band)].sort_values(['band', 'event_year', 'event_month'])
    P('  all events of these bands:')
    P(E[['band', 'event_type', 'event_date', 'age_code', 'iso_subdivision', 'lat_dd', 'lon_dd', 'how_obtained_code', 'who_obtained_code',
         'present_condition', 'coordinates_precision_code', 'bird_status']].to_string(index=False))
    P(f'\ndone {time.time() - t0:.0f}s')


def chan_fit_fast(d, y):
    x = np.log1p(np.asarray(d) / D0); y = np.asarray(y, float)
    nl = lambda t: -np.sum(y * (t[0] - t[1] * x) - np.logaddexp(0, t[0] - t[1] * x))
    r = minimize(nl, [-1.0, 0.0], method='BFGS')
    return expit(r.x[0]), r.x[1]


if __name__ == '__main__':
    main()
