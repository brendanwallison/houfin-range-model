"""Reference-model dispersal kernels from the CURRENT banding records (regref, 2026-11-19; pre-registration in
SANDBOX_INVASION_SHAPE_2026-11.md, "SIMPLIFIED REFERENCE MODEL").

Kernel k(d) = a / (b Gamma(1/a)) exp(-(d/b)^a): the radial density of the V&L area density exp(-(r/b)^a)/r the model uses.
NO separate departure rate: k covers staying too (departure pinned at 1 in the model).

Records = the rows of natal_records_mayjul_enc_noapr_nativeadult.npz rebuilt from the raw BBL pairs (mk_records_variants /
mk_recC build path; multiset asserted) so each record has raw coordinates.

Likelihood (cell-censored, all records): the observed (survivor-found) distance density of record i is
  g_i(d) ~ k(d) S(d) R_i(d) L_i(d)
  S(d)   = ASSUMED survival as a function of move distance (not identifiable from survivor distances alone):
           none | 'Sp' = mode B's own path survival vs distance (straight paths through the fitted Sa / Sj fields, the model's
           land-normalised path average u = 0..19/20, breeder-weighted origins 1966-2025, 16 directions; juvenile
           sig(mean logit Sa) sig(mean logit Sj/Sa), adult sig(mean logit Sa)); per age and origin region
           | 'Sx' = exp(-d / L), L set so S(500) = half the primary's S(500).
  R_i(d) = destination reporting (variant 'R'): ring mean of exp(beta_n h(e)) over land cells at distance d (mode-B
           beta_n = -1 + 3 rh_q_natal; h = HYDE log1p land use, 1966-2025 mean per cell); live recaptures R = 1 (as natal_lik).
  L_i(d) = land share of the ring (natal_corrected_fit.annulus_land).
  stay (same model cell): int g_i (1 - p_out) / int g_i;  leaver at d: g_i(d) p_out(d) / int g_i, p_out(r) = P(a move r from a
  uniform point leaves its 54-km square).
Reported per group: pre-mortality kernel k (a, b, mean, 90% profile on the mean, the profile point at the upper bound = 11-11
rule), its stay share / leaver median / P(>250, 500, 1000); the survivor-scale prediction (k S) against the records.
Also: movers-only 11-11 fit (continuity), West fallback, tail mixtures, single-jump vs cumulative displacement.

Usage (WSL): taskset -c 24-31 python regref_kernels.py OUT_DIR
"""
import os, sys, json, pickle, time
import numpy as np, pandas as pd
from scipy.optimize import minimize, minimize_scalar, brentq
from scipy.special import gammaln, gammaincc
from scipy.interpolate import PchipInterpolator
SB = '/mnt/c/Dev/houfin-range-model/research/exp/invasion_sandbox'
SP = '/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad'
sys.path.insert(0, SB); sys.path.insert(0, f'{SP}/nucal')
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
sys.argv = sys.argv[:1] + [OUT + '/_regk_unused']
import natal_corrected_fit as ncf
import regk_bbl_fit as rbf
import nucal_lib as L

NBOOT = int(os.environ.get('NBOOT', 100)); NPROC = int(os.environ.get('NPROC', 8))
CACHE = os.environ.get('CACHE', '/mnt/e/Datasets/houfin/grid54/sandbox/REGREF/cache')
os.makedirs(CACHE, exist_ok=True)
REC = f'{SP}/band_season/natal_records_mayjul_enc_noapr_nativeadult.npz'
MODEB = '/mnt/e/Datasets/houfin/tacc_mirror_1116/DUMPS2/modeB.npz'
PARB = '/mnt/e/Datasets/houfin/tacc_mirror_1116/SETTLE_refit/modeB/best_params.npz'
HYDE = '/mnt/e/Datasets/houfin/grid54/sandbox/MV/hyde_log1p_land.npz'
LIVE = ('66', '53', '10', '16')
Z90 = 2.705543454095404 / 2
LA_LO, LA_HI = np.log(.12), np.log(4.0)
g = np.load('/mnt/e/Datasets/houfin/grid54/sandbox/F2_step39_veit_fixed_s41/cells.npz'); lat, lon = g['lat'], g['lon']
years = np.arange(1902, 2026); T = years.size
log = open(f'{OUT}/report.txt', 'w')
t0 = time.time()


def P(*x):
    s = ' '.join(str(v) for v in x); print(s, flush=True); log.write(s + '\n'); log.flush()


# ------------------------------------------------------------------ records (rebuild with raw coordinates; cached)
def kept(pr):
    keep = []
    for i, (_, r) in enumerate(pr.iterrows()):
        c = int(np.argmin(L.hav(r.lat_dd_b, r.lon_dd_b, lat, lon))); d = int(np.argmin(L.hav(r.lat_dd_e, r.lon_dd_e, lat, lon)))
        if L.hav(r.lat_dd_b, r.lon_dd_b, lat[c], lon[c]) > 60.0 or L.hav(r.lat_dd_e, r.lon_dd_e, lat[d], lon[d]) > 60.0:
            continue
        if int(r.event_year_b) < years[0] or int(r.event_year_b) > years[-1]:
            continue
        keep.append(i)
    pr = pr.iloc[keep].copy()
    rec, _ = L.map_records(pr, years, lat, lon)
    live = np.isin(pr.how_obtained_code_e.astype(str).values, LIVE).astype(np.int64)
    pr['c'], pr['dc'], pr['t'], pr['gap'], pr['reg'], pr['live'] = rec[:, 0], rec[:, 1], rec[:, 2], rec[:, 3], rec[:, 4], live
    return pr


def recC_pairs(jp, apA):
    m = pickle.load(open('/mnt/e/Datasets/houfin/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_mgmt_specpres2_seed1/metadata.pkl', 'rb'))
    ip = np.asarray(m['initpop_latent'])[np.asarray(m['land_rows']), np.asarray(m['land_cols'])]; w = ip / ip.max()
    cols = ['band', 'event_type', 'event_day', 'event_month', 'event_year', 'lat_dd', 'lon_dd', 'age_code', 'how_obtained_code']
    df = pd.read_csv(L.BBL_CSV, usecols=cols, dtype=str)
    for c in ('event_day', 'event_month', 'event_year', 'lat_dd', 'lon_dd'):
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=['event_month', 'event_year', 'lat_dd', 'lon_dd'])
    B = df[(df.event_type == 'B') & df.age_code.isin(list(L.ADULT_AGES)) & df.event_month.between(1, 12)]
    cb = np.array([int(np.argmin(L.hav(a, b, lat, lon))) for a, b in zip(B.lat_dd.values, B.lon_dd.values)])
    nat = np.flatnonzero(w > 0.01); dn = np.array([L.hav(lat[i], lon[i], lat[nat], lon[nat]).min() for i in range(len(lat))])
    B = B[((w > 0.01) | (dn <= 80.0))[cb]]
    E = df[(df.event_type == 'E') & df.event_month.between(1, 12) & (df.how_obtained_code.fillna('') != '98')]
    mm = B.merge(E, on='band', suffixes=('_b', '_e')); mm = mm[mm.event_year_e > mm.event_year_b]
    mm = mm.assign(_k=mm.event_year_e * 400 + mm.event_month_e * 32 + mm.event_day_e.fillna(15)).sort_values('_k', kind='stable')
    mm = mm.drop_duplicates('band', keep='first').drop(columns='_k')
    return mm[~mm.band.isin(set(jp.band) | set(apA.band))]


D = np.load(MODEB)
lr, lc = D['land_rows'], D['land_cols']; NL = lr.size
Na = D['Na_grid'][:, lr, lc]
x = Na / np.maximum(D['K_flat'].reshape(T, -1), 1e-6)
occ = x >= .05; first = np.where(occ.any(0), np.argmax(occ, 0), T)
if os.path.exists(f'{CACHE}/juv_records.csv'):
    J = pd.read_csv(f'{CACHE}/juv_records.csv'); A = pd.read_csv(f'{CACHE}/adult_records.csv')
else:
    jp = L.read_pairs(L.JUV_AGES, (4, 9), (5, 7)); apA = L.read_pairs(L.ADULT_AGES, (5, 7), (5, 7))
    J = kept(jp); A = pd.concat([kept(apA), kept(recC_pairs(jp, apA))], ignore_index=True)
    for df in (J, A):
        t1 = np.clip(df.t.values + 1, 1, T - 1)
        df['ysc'] = (t1 - first[df.c.values]).astype(float)
        df['d'] = L.hav(df.lat_dd_b.values, df.lon_dd_b.values, df.lat_dd_e.values, df.lon_dd_e.values)
        df['left'] = df.c.values != df.dc.values
    A['enc_mj'] = A.event_month_e.astype(float).between(5, 7)
    J.to_csv(f'{CACHE}/juv_records.csv', index=False); A.to_csv(f'{CACHE}/adult_records.csv', index=False)
Z = np.load(REC)
key = lambda df: sorted(map(tuple, df[['c', 'dc', 't', 'gap', 'reg', 'live']].values.astype(np.int64).tolist()))
assert key(J) == sorted(map(tuple, Z['juv'].astype(np.int64).tolist())), 'juvenile rebuild != records file'
assert key(A) == sorted(map(tuple, Z['adult'].astype(np.int64).tolist())), 'adult rebuild != records file'
P(f'records matched to {os.path.basename(REC)}: juveniles {len(J)}, adults {len(A)} (adults with May-Jul encounter {int(A.enc_mj.sum())})')
P('colonisation: years since the first mode-B year with A/K >= .05 at the origin cell, at the dispersal year (t + 1) = natal_split.py')

# ------------------------------------------------------------------ S(d): mode B's own path survival vs distance
SD_D = np.array([0, 5, 10, 20, 30, 40, 54, 75, 100, 125, 150, 200, 250, 300, 400, 500, 600, 800, 1000, 1250, 1500, 2000, 2500, 3000.])


def path_survival_curves():
    if os.path.exists(f'{CACHE}/sd_curves.json'):
        return json.load(open(f'{CACHE}/sd_curves.json'))
    Ny, Nx = D['Na_grid'].shape[1:]
    Sa, Sj = D['Sa_flat'], D['Sj_flat']
    la = np.log(Sa) - np.log1p(-Sa); rj = np.clip(Sj / Sa, 1e-9, 1 - 1e-9); lj = np.log(rj) - np.log1p(-rj)
    land = np.zeros((Ny, Nx), bool); land[lr, lc] = True
    idx = -np.ones((Ny, Nx), int); idx[lr, lc] = np.arange(NL)
    th = np.arange(16) * 2 * np.pi / 16; U = np.arange(20) / 20.0
    reg = np.where(lon < -100, 0, np.where(lon >= -95, 1, -1))
    yrs = np.arange(1966, 2026, 3) - 1902
    out = {}
    acc = {(age, r): np.zeros((len(SD_D), 2)) for age in ('juv', 'ad') for r in (0, 1)}
    chk = {r: np.zeros(2) for r in (0, 1)}
    for t in yrs:
        w = Na[t]
        for di, dd in enumerate(SD_D):
            for tt in th:
                dy, dx = dd / 54.0 * np.sin(tt), dd / 54.0 * np.cos(tt)
                er, ec = np.rint(lr + dy).astype(int), np.rint(lc + dx).astype(int)
                ok = (er >= 0) & (er < Ny) & (ec >= 0) & (ec < Nx)
                ok[ok] &= land[er[ok], ec[ok]]
                sa_ = np.zeros(NL); sj_ = np.zeros(NL); n_ = np.zeros(NL)
                for u in U:
                    pr, pc = np.rint(lr + u * dy).astype(int), np.rint(lc + u * dx).astype(int)
                    v = (pr >= 0) & (pr < Ny) & (pc >= 0) & (pc < Nx)
                    v[v] &= land[pr[v], pc[v]]
                    k = idx[pr[v], pc[v]]
                    sa_[v] += la[t, k]; sj_[v] += lj[t, k]; n_[v] += 1
                n_ = np.maximum(n_, 1)
                qa = 1 / (1 + np.exp(-sa_ / n_)); qj = qa / (1 + np.exp(-sj_ / n_))
                for r in (0, 1):
                    m = ok & (reg == r)
                    acc[('juv', r)][di] += [np.sum(w[m] * qj[m]), np.sum(w[m])]
                    acc[('ad', r)][di] += [np.sum(w[m] * qa[m]), np.sum(w[m])]
    for (age, r), a in acc.items():
        s = a[:, 0] / np.maximum(a[:, 1], 1e-300)
        out[f'{age}_{"West" if r == 0 else "East"}'] = dict(d=SD_D.tolist(), S_abs=s.tolist(), S=(s / s[0]).tolist())
    # rough check vs the model's own Q_flat: piece-mass-weighted mean Q over all land cells 1966-2025 (uniform cells), against the
    # straight-path curve weighted by mode B's juvenile kernel, uniform origins (computed for the West+East pooled curve)
    m_k = D['lk_juv_real'].reshape(12, -1).sum(1)
    Qm = float((D['Q_flat'][64:] * m_k[None, None]).sum(-1).mean() / m_k.sum())
    out['_check_model_Qflat_mean'] = Qm
    json.dump(out, open(f'{CACHE}/sd_curves.json', 'w'), indent=1)
    return out


SDC = path_survival_curves()
for k_, v in SDC.items():
    if not k_.startswith('_'):
        P(f'  S(d) {k_}: ' + ', '.join(f'{int(d)} {s:.3f}' for d, s in zip(v['d'], v['S']) if d in (0, 54, 100, 200, 300, 500, 1000, 2000))
          + f'  (absolute at 0 km {v["S_abs"][0]:.3f})')
P(f'  model check: mode B mean juvenile path survival Q over pieces/cells 1966-2025 {SDC["_check_model_Qflat_mean"]:.3f}')

# ------------------------------------------------------------------ geometry: radial grid, p_out, land / reporting annuli
RG = np.concatenate([np.logspace(-9, 0, 1500, endpoint=False), np.logspace(0, np.log10(6000.0), 4500)])
TWG = np.zeros_like(RG); dR = np.diff(RG); TWG[:-1] += dR / 2; TWG[1:] += dR / 2; TWG[0] += RG[0]


def p_out_grid(r, n=120, nb=720, cell=54.0):
    u = (np.arange(n) + .5) / n * cell; X, Y = np.meshgrid(u, u); X, Y = X.ravel(), Y.ravel()
    th = np.arange(nb) * 2 * np.pi / nb; c, s = np.cos(th), np.sin(th)
    out = np.ones_like(r)
    for i, ri in enumerate(r):
        if ri >= cell * np.sqrt(2):
            break
        x2 = X[:, None] + ri * c[None]; y2 = Y[:, None] + ri * s[None]
        out[i] = 1.0 - ((x2 >= 0) & (x2 < cell) & (y2 >= 0) & (y2 < cell)).mean()
    return out


sites = pd.concat([J, A])[['lat_dd_b', 'lon_dd_b']].drop_duplicates().reset_index(drop=True)
skey = {(a, b): k for k, (a, b) in enumerate(zip(sites.lat_dd_b, sites.lon_dd_b))}
if os.path.exists(f'{CACHE}/geom.npz'):
    _z = np.load(f'{CACHE}/geom.npz'); POUT, LS, LR = _z['pout'], _z['LS'], _z['LR']
    assert LS.shape[0] == len(sites)
else:
    POUT = p_out_grid(RG)
    M = ncf.land_raster(cache=rbf.LAND_CACHE)
    ncf.R = RG[RG >= 1.0]
    Lhi = ncf.annulus_land(sites.lat_dd_b.values, sites.lon_dd_b.values, M)
    LS = np.concatenate([np.ones((len(sites), (RG < 1.0).sum())), Lhi], 1)
    # reporting ring: land(point) x exp(beta_n hbar(nearest land cell)) on a coarse radius grid, interpolated onto RG
    beta_n = -1.0 + 3.0 * float(np.load(PARB)['rh_q_natal'])
    hb = np.load(HYDE)['h'][64:].mean(0)
    from scipy.spatial import cKDTree
    xyz = lambda la_, lo_: np.stack([np.cos(np.radians(la_)) * np.cos(np.radians(lo_)), np.cos(np.radians(la_)) * np.sin(np.radians(lo_)), np.sin(np.radians(la_))], -1)
    tree = cKDTree(xyz(lat, lon))
    RR = np.concatenate([[1.0], np.logspace(np.log10(5.0), np.log10(6000.0), 70)])
    thb = np.radians(np.arange(180) * 2.0)
    LRc = np.zeros((len(sites), RR.size))
    for i, (la0, lo0) in enumerate(zip(np.radians(sites.lat_dd_b.values), np.radians(sites.lon_dd_b.values))):
        dl = RR / 6371.0
        s2 = np.sin(la0) * np.cos(dl)[:, None] + np.cos(la0) * np.sin(dl)[:, None] * np.cos(thb)[None]
        la2 = np.arcsin(np.clip(s2, -1, 1))
        lo2 = lo0 + np.arctan2(np.sin(thb)[None] * np.sin(dl)[:, None] * np.cos(la0), np.cos(dl)[:, None] - np.sin(la0) * s2)
        la2d, lo2d = np.degrees(la2), (np.degrees(lo2) + 180) % 360 - 180
        r_ = np.floor((ncf.LAT0 - la2d) / ncf.RES).astype(int); c_ = np.floor((lo2d - ncf.LON0) / ncf.RES).astype(int)
        okk = (r_ >= 0) & (r_ < ncf.NLAT) & (c_ >= 0) & (c_ < ncf.NLON)
        lnd = np.zeros(r_.shape); lnd[okk] = M[r_[okk], c_[okk]]
        dist, j = tree.query(xyz(la2d, lo2d).reshape(-1, 3)); dist, j = dist.reshape(la2d.shape) * 6371, j.reshape(la2d.shape)
        rho = np.where(dist < 45.0, np.exp(beta_n * hb[j]), 0.0)
        LRc[i] = (lnd * rho).mean(1)
    LR = np.stack([np.interp(np.log(np.maximum(RG, 1.0)), np.log(RR), LRc[i]) for i in range(len(sites))])
    np.savez(f'{CACHE}/geom.npz', pout=POUT, LS=LS, LR=LR, beta_n=beta_n)
P(f'{len(sites)} banding sites; geometry ready ({time.time() - t0:.0f}s); p_out(27) {np.interp(27, RG, POUT):.3f}, p_out(54) {np.interp(54, RG, POUT):.3f}; '
  f'reporting beta_n {float(np.load(f"{CACHE}/geom.npz")["beta_n"]):.3f}')


def S_curve(name, age, region):
    if name == 'none':
        return np.ones_like(RG)
    c = SDC[f'{"juv" if age == "juv" else "ad"}_{"West" if region == "West" else "East"}']
    d_, s_ = np.asarray(c['d']), np.asarray(c['S'])
    sp = np.exp(PchipInterpolator(d_, np.log(s_), extrapolate=False)(np.minimum(RG, d_[-1])))
    if name == 'Sp':
        return sp
    s500 = float(np.exp(np.interp(500.0, d_, np.log(s_))))
    Lx = 500.0 / np.log(1.0 / (.5 * s500))
    return np.exp(-RG / Lx)


def Lx_of(age, region):
    c = SDC[f'{"juv" if age == "juv" else "ad"}_{"West" if region == "West" else "East"}']
    s500 = float(np.exp(np.interp(500.0, c['d'], np.log(c['S']))))
    return 500.0 / np.log(1.0 / (.5 * s500))


class G:
    def __init__(self, df, Sname, age, region, rep=False):
        self.n = len(df); self.stay = ~df.left.values.astype(bool); self.d = df.d.values
        ii = [skey[(a, b)] for a, b in zip(df.lat_dd_b, df.lon_dd_b)]
        Ls = LS[ii]
        if rep:   # public reports carry the reporting ring; live recaptures none (natal_public_only)
            Ls = np.where(df.live.values[:, None] == 1, Ls, LR[ii])
        S = S_curve(Sname, age, region)
        self.W = Ls * S[None, :]
        self.lnS_d = np.log(np.maximum(np.interp(self.d, RG, S), 1e-300))
        self.pod = np.maximum(np.interp(self.d, RG, POUT), 1e-12)


def logf(r, a, b):
    return np.log(a) - np.log(b) - gammaln(1 / a) - (np.maximum(r, 1e-300) / b) ** a


def b_of_mean(mu, a):
    return mu * np.exp(gammaln(1 / a) - gammaln(2 / a))


def kern(r, comps):
    return sum(w * np.exp(logf(r, a, b)) for w, a, b in comps)


def nll_comps(g, comps):
    fw = kern(RG, comps) * TWG
    Zi = g.W @ fw; Si = g.W @ (fw * (1 - POUT))
    ll = np.where(g.stay, np.log(np.maximum(Si, 1e-300)), np.log(np.maximum(kern(g.d, comps), 1e-300)) + g.lnS_d + np.log(g.pod)) \
        - np.log(np.maximum(Zi, 1e-300))
    return -ll.sum()


def nll_full(g, lmu, la, tail=None):
    a = np.exp(la); b = b_of_mean(np.exp(lmu), a)
    comps = [(1.0, a, b)] if tail is None else [(1 - tail[0], a, b), (tail[0], tail[1], tail[2])]
    return nll_comps(g, comps)


def fit_full(g, starts=None, tail=None):
    starts = starts or [[np.log(m), np.log(a)] for m in (3, 15, 60, 200) for a in (.2, .35, .6, 1.0)]
    best = None
    for s in starts:
        r = minimize(lambda t: nll_full(g, min(t[0], np.log(2e4)), np.clip(t[1], LA_LO, LA_HI), tail), s, method='Nelder-Mead',
                     options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    lm, la = min(best.x[0], np.log(2e4)), float(np.clip(best.x[1], LA_LO, LA_HI))
    return dict(mean=float(np.exp(lm)), a=float(np.exp(la)), b=float(b_of_mean(np.exp(lm), np.exp(la))), nll=float(best.fun),
                a_at_bound=bool(la <= LA_LO + 1e-3 or la >= LA_HI - 1e-3))


def prof_full(g, lm, a_fixed=None):
    if a_fixed is not None:
        return nll_full(g, lm, np.log(a_fixed)), np.log(a_fixed)
    r = minimize_scalar(lambda la: nll_full(g, lm, la), bounds=(LA_LO, LA_HI), method='bounded', options=dict(xatol=1e-6))
    return float(r.fun), float(r.x)


def interval_full(g, f0, a_fixed=None):
    lm0 = np.log(f0['mean']); base = min(f0['nll'], prof_full(g, lm0, a_fixed)[0])
    h = lambda lm: prof_full(g, lm, a_fixed)[0] - base - Z90
    out = []
    for sgn in (-1, 1):
        prev, found = lm0, np.nan
        for step in (.05, .1, .2, .4, .8, 1.6, 3.2, 5.0):
            xx = lm0 + sgn * step
            if h(xx) > 0:
                found = brentq(h, min(prev, xx), max(prev, xx), xtol=1e-6); break
            prev = xx
        out.append(found)
    aa = [np.exp(prof_full(g, v, a_fixed)[1]) if np.isfinite(v) else np.nan for v in out]
    return dict(lo=float(np.exp(out[0])), hi=float(np.exp(out[1])), a_lo=float(aa[0]), a_hi=float(aa[1]))


def stats(comps, S=None):
    """land-free stats of the kernel (S None) or of the survivor-scale distribution k S."""
    fw = kern(RG, comps) * TWG * (1.0 if S is None else S)
    fw = fw / fw.sum()
    stay = float((fw * (1 - POUT)).sum())
    lv = fw * POUT; cdf = np.cumsum(lv) / lv.sum()
    sf = lambda x0: float(fw[RG > x0].sum())
    return dict(stay=stay, leaver_median=float(np.interp(.5, cdf, RG)), mean=float((fw * RG).sum()),
                gt250=sf(250.0), gt500=sf(500.0), gt1000=sf(1000.0))


def observed(df):
    lv = df.d[df.left.astype(bool)]
    return dict(n=len(df), movers=int((df.d >= 1).sum()), leavers=int(df.left.sum()), stay=float(1 - df.left.mean()),
                leaver_median=float(lv.median()) if len(lv) else np.nan, gt250=float((df.d > 250).mean()),
                gt500=float((df.d > 500).mean()), gt1000=float((df.d > 1000).mean()), dmax=float(df.d.max()))


def _boot(args):
    df, seed, Sname, age, region = args
    rng = np.random.default_rng(seed); gb = G(df.iloc[rng.integers(0, len(df), len(df))], Sname, age, region)
    f = fit_full(gb, starts=[[np.log(m), np.log(a)] for m in (10, 60, 200) for a in (.25, .5, 1.0)])
    return f['mean'], f['a']


def boot(df, Sname, age, region):
    from multiprocessing import Pool
    with Pool(NPROC) as pool:
        return np.array(pool.map(_boot, [(df, 7000 + i, Sname, age, region) for i in range(NBOOT)]))


fmt = lambda s: (f'stay {s["stay"]:.3f}, leaver median {s["leaver_median"]:.0f}, mean {s["mean"]:.0f}, '
                 f'>250 {s["gt250"]:.3f}, >500 {s["gt500"]:.4f}, >1000 {s["gt1000"]:.4f}')
EAST = lambda df: df.lon_dd_b.values >= -95
GROUPS = [('juv', 'West', J[J.lon_dd_b.values < -100]), ('juv', 'East-all', J[EAST(J)]),
          ('juv', 'East-core', J[EAST(J) & (J.ysc.values > 15)]), ('juv', 'East-front', J[EAST(J) & (J.ysc.values <= 15)])]
for tag, Ad in (('cur', A), ('mj', A[A.enc_mj.values.astype(bool)])):
    GROUPS += [(f'adult_{tag}', 'West', Ad[Ad.lon_dd_b.values < -100]), (f'adult_{tag}', 'East-all', Ad[EAST(Ad)]),
               (f'adult_{tag}', 'East-core', Ad[EAST(Ad) & (Ad.ysc.values > 15)]),
               (f'adult_{tag}', 'East-front', Ad[EAST(Ad) & (Ad.ysc.values <= 15)])]
P(f'S(d) sensitivity: exp(-d/L), L (km) juv W {Lx_of("juv", "West"):.0f} / E {Lx_of("juv", "East"):.0f}, adult W {Lx_of("ad", "West"):.0f} / E {Lx_of("ad", "East"):.0f}')

rows = {}
VARS = [('none', False), ('Sp', False), ('Sx', False), ('Sp', True)]
P('\n== KERNEL FITS (cell-censored, all records). k = pre-mortality kernel; "pred" = survivor-scale k S (land-free) vs records')
for age, rg, df in GROUPS:
    ob = observed(df); r = dict(age=age, region=rg, **{f'obs_{k}': v for k, v in ob.items()})
    P(f'\n  {age} {rg}: n {ob["n"]}, movers (>= 1 km) {ob["movers"]}, cell leavers {ob["leavers"]} | RECORDS stay {ob["stay"]:.3f}, '
      f'leaver median {ob["leaver_median"]:.0f}, >250 {ob["gt250"]:.3f}, >500 {ob["gt500"]:.4f}, >1000 {ob["gt1000"]:.4f}, max {ob["dmax"]:.0f} km')
    if ob['leavers'] < 3:
        P('    too few leavers, skipped'); rows[(age, rg)] = r; continue
    for Sname, rep in VARS:
        tag = Sname + ('R' if rep else '')
        g_ = G(df, Sname, age, rg, rep); f = fit_full(g_)
        Sv = S_curve(Sname, age, rg)
        ks, ps = stats([(1, f['a'], f['b'])]), stats([(1, f['a'], f['b'])], Sv)
        r.update({f'{tag}_a': f['a'], f'{tag}_b': f['b'], f'{tag}_mean': f['mean'], f'{tag}_nll': f['nll'], f'{tag}_bound': f['a_at_bound'],
                  **{f'{tag}_k_{k}': v for k, v in ks.items()}, **{f'{tag}_pred_{k}': v for k, v in ps.items()}})
        line = f'    [{tag:4s}] a {f["a"]:.3f} b {f["b"]:.4g} mean {f["mean"]:.1f} km (a at bound {f["a_at_bound"]})'
        if tag in ('none', 'Sp'):
            iv = interval_full(g_, f)
            r.update({f'{tag}_lo': iv['lo'], f'{tag}_hi': iv['hi'], f'{tag}_a_hi': iv['a_hi']})
            line += f' [90% {iv["lo"]:.1f}, {iv["hi"]:.1f}], a at upper {iv["a_hi"]:.3f}'
            if np.isfinite(iv['hi']):
                bh = float(b_of_mean(iv['hi'], iv['a_hi'])); uk = stats([(1, iv['a_hi'], bh)]); up = stats([(1, iv['a_hi'], bh)], Sv)
                r.update({f'{tag}up_a': iv['a_hi'], f'{tag}up_b': bh, f'{tag}up_mean': iv['hi'],
                          **{f'{tag}up_k_{k}': v for k, v in uk.items()}, **{f'{tag}up_pred_{k}': v for k, v in up.items()}})
        P(line); P(f'           kernel k: {fmt(ks)}'); P(f'           pred k S: {fmt(ps)}')
        if f'{tag}up_a' in r:
            P(f'           UPPER (mean {r[tag + "up_mean"]:.1f}, a {r[tag + "up_a"]:.3f}, b {r[tag + "up_b"]:.4g}): k {fmt({k[len(tag) + 5:]: v for k, v in r.items() if k.startswith(tag + "up_k_")})}')
    if NBOOT:
        bt = boot(df, 'Sp', age, rg)
        r.update(Sp_boot_a5=float(np.percentile(bt[:, 1], 5)), Sp_boot_a95=float(np.percentile(bt[:, 1], 95)),
                 Sp_boot_m5=float(np.percentile(bt[:, 0], 5)), Sp_boot_m95=float(np.percentile(bt[:, 0], 95)))
    r['unstable'] = bool(r.get('Sp_bound') or not np.isfinite(r.get('Sp_hi', np.nan)) or
                         (NBOOT and r['Sp_boot_a95'] / max(r['Sp_boot_a5'], 1e-9) > 3))
    P(f'    Sp bootstrap a 5-95% [{r.get("Sp_boot_a5", np.nan):.3f}, {r.get("Sp_boot_a95", np.nan):.3f}], mean [{r.get("Sp_boot_m5", np.nan):.0f}, '
      f'{r.get("Sp_boot_m95", np.nan):.0f}] -> unstable (pre-registered 11-11 rule) {r["unstable"]}')
    mv = df[df.d >= 1]
    if len(mv) >= 3:   # movers-only, 11-11 procedure (continuity)
        ncf.R = RG[RG >= 1.0]; ncf.TW = np.zeros_like(ncf.R); _d = np.diff(ncf.R); ncf.TW[:-1] += _d / 2; ncf.TW[1:] += _d / 2
        Dm = ncf.Data(mv.d.values, LS[[skey[(a, b)] for a, b in zip(mv.lat_dd_b, mv.lon_dd_b)]][:, RG >= 1.0])
        fm = rbf.fit_free(Dm); pm = rbf.profile(Dm, fm)
        r.update(mov_a=fm['a'], mov_mean=fm['mean'], mov_lo=pm['lo'], mov_hi=pm['hi'], mov_k0=1 - ncf.leaver_stats(fm['a'], fm['b'])[0])
        P(f'    movers-only (11-11 procedure): a {fm["a"]:.3f} mean {fm["mean"]:.1f} [{pm["lo"]:.1f}, {pm["hi"]:.1f}]; its own-cell mass '
          f'{r["mov_k0"]:.3f} vs records stay {ob["stay"]:.3f}')
    rows[(age, rg)] = r
    P(f'    ({time.time() - t0:.0f}s)')
pd.DataFrame(list(rows.values())).to_csv(f'{OUT}/kernels.csv', index=False, float_format='%.6g')

# ------------------------------------------------------------------ West fallback (pre-registered 11-11 rule) under Sp
P('\n== WEST FALLBACK under Sp: East-all shape, b fitted (used only if the West free shape is unstable)')
fb = {}
for age in sorted({a for a, _, _ in GROUPS}):
    w, e = rows.get((age, 'West')), rows.get((age, 'East-all'))
    if not w or 'Sp_a' not in w or not e or 'Sp_a' not in e:
        continue
    dfw = [d for a_, r_, d in GROUPS if a_ == age and r_ == 'West'][0]; g_ = G(dfw, 'Sp', age, 'West')
    for lab, ae in (('point', e['Sp_a']), ('upper', e.get('Spup_a', np.nan))):
        if not np.isfinite(ae):
            continue
        rr = minimize_scalar(lambda lm: nll_full(g_, lm, np.log(ae)), bounds=(np.log(.05), np.log(2e4)), method='bounded')
        f0 = dict(mean=float(np.exp(rr.x)), nll=float(rr.fun)); iv = interval_full(g_, f0, a_fixed=ae)
        mu = f0['mean'] if lab == 'point' else iv['hi']; bb = float(b_of_mean(mu, ae))
        fb[f'{age}_{lab}'] = dict(a=ae, mean=mu, b=bb, lo=iv['lo'], hi=iv['hi'], nll=f0['nll'], free_nll=w['Sp_nll'],
                                  **{f'k_{k}': v for k, v in stats([(1, ae, bb)]).items()},
                                  **{f'pred_{k}': v for k, v in stats([(1, ae, bb)], S_curve('Sp', age, 'West')).items()})
        P(f'  {age} West @ East {lab} shape a {ae:.3f}: mean {f0["mean"]:.1f} [{iv["lo"]:.1f}, {iv["hi"]:.1f}] -> used {mu:.1f} (b {bb:.4g}); '
          f'nll {f0["nll"]:.2f} vs free {w["Sp_nll"]:.2f}; k {fmt(stats([(1, ae, bb)]))}')

# ------------------------------------------------------------------ tail-augmented juvenile kernels (East-all, Sp)
P('\n== TAIL-AUGMENTED juvenile kernels, East-all, primary S(d): k = (1 - w) Weibull(refitted) + w exponential (mean 500 km); '
  'w set so the KERNEL P(single move > 1000 km) = target')
tails = {}
dfE = [d for a_, r_, d in GROUPS if a_ == 'juv' and r_ == 'East-all'][0]; gE = G(dfE, 'Sp', 'juv', 'East-all')
TA, TB = 1.0, 500.0
for target in (.005, .01, .02):
    w = target / np.exp(-1000.0 / TB)
    for _ in range(6):
        f = fit_full(gE, tail=(w, TA, TB)); comps = [(1 - w, f['a'], f['b']), (w, TA, TB)]
        p1k = stats(comps)['gt1000']
        w = float(np.clip(w * target / max(p1k, 1e-12), 0, .5))
    f = fit_full(gE, tail=(w, TA, TB)); comps = [(1 - w, f['a'], f['b']), (w, TA, TB)]
    ks, ps = stats(comps), stats(comps, S_curve('Sp', 'juv', 'East'))
    base = rows[('juv', 'East-all')]['Sp_nll']
    tails[str(target)] = dict(w=w, a=f['a'], b=f['b'], short_mean=f['mean'], nll=f['nll'], dnll=f['nll'] - base,
                              **{f'k_{k}': v for k, v in ks.items()}, **{f'pred_{k}': v for k, v in ps.items()})
    P(f'  target {target:.3f}: w {w:.4f}; short part a {f["a"]:.3f} b {f["b"]:.4g} mean {f["mean"]:.1f}; nll {f["nll"]:.2f} '
      f'(+{f["nll"] - base:.2f} vs no tail)'); P(f'      kernel k: {fmt(ks)}'); P(f'      pred k S: {fmt(ps)}')

# ------------------------------------------------------------------ single jump vs cumulative wandering (kernels only)
P('\n== NET DISPLACEMENT after 1, 2, 3, 5 years (juvenile move, then one adult move per year; random directions; the '
  'pre-mortality kernels under Sp point estimates; no habitat / survival / land) -- East-all, current adults')
rng = np.random.default_rng(1)


def draw(comps, n):
    fw = kern(RG, comps) * TWG; cdf = np.cumsum(fw) / fw.sum()
    return np.interp(rng.random(n), cdf, RG)


jr, ar = rows[('juv', 'East-all')], rows[('adult_cur', 'East-all')]
cum = {}
for lab, jc in [('no tail', [(1, jr['Sp_a'], jr['Sp_b'])])] + [(f'tail {k}', [(1 - v['w'], v['a'], v['b']), (v['w'], TA, TB)]) for k, v in tails.items()]:
    n = 400000; pos = np.zeros((n, 2)); out = []
    for yr in range(1, 6):
        dd = draw(jc, n) if yr == 1 else draw([(1, ar['Sp_a'], ar['Sp_b'])], n)
        th = rng.random(n) * 2 * np.pi; pos += dd[:, None] * np.stack([np.cos(th), np.sin(th)], 1)
        if yr in (1, 2, 3, 5):
            nd = np.hypot(pos[:, 0], pos[:, 1])
            out.append(dict(year=yr, median=float(np.median(nd)), gt500=float((nd > 500).mean()), gt1000=float((nd > 1000).mean())))
    cum[lab] = out
    P(f'  {lab}: ' + ' | '.join(f'y{o["year"]} median {o["median"]:.0f} >500 {o["gt500"]:.4f} >1000 {o["gt1000"]:.4f}' for o in out))
json.dump(dict(groups={f'{k[0]}|{k[1]}': v for k, v in rows.items()}, fallback=fb, tails=tails, tail_component=dict(a=TA, b=TB),
               cumulative=cum, sd_curves=SDC, Sx_L={f'{a}_{r}': Lx_of(a, r) for a in ('juv', 'ad') for r in ('West', 'East')}),
          open(f'{OUT}/kernels.json', 'w'), indent=1, default=float)
P(f'done {time.time() - t0:.0f}s')
