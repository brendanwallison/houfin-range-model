"""bbs_lag.py (12-08, editor item 5): lagged source -> sink correlation of BBS abundance changes (after Tittler, Fahrig &
Villard 2006), on the DATA first and then on the MODEL (CAND2 best fit; provisional).
Series unit: BBS observer-route (the fit's obs_obsroute_idx; removes observer changes), its cell and year from the fit's data.
Route classes from the model's cells (11-17 occupancy rule): strong source = occupied & C > 1.05, habitat sink = occupied &
potential growth < 1, required in BOTH 1994-2009 and 2010-2025 (stable class); years 1994-2025.
Per series: g_t = log(count_t + 1) - log(count_{t-1} + 1) for consecutive surveyed years only.
Pairs (source series s, sink series k) with cell-centre distance in bands 0-100, 100-200, 200-400, 400-800 km (different cells):
r_L = corr(g_s[t], g_k[t + L]) over years where both exist (>= 8 points), L = 0..3; also the REVERSE direction
corr(g_k[t], g_s[t + L]) as the control (sink leading source) and source-source pairs as a reference.
Summary: mean Fisher-z back-transformed, by band x lag x direction, with a series-block bootstrap 90 % interval (resample source
and sink series with replacement, 200 reps).
MODEL version: the same series built from the fitted breeders of the series' cell (states Na of year t - 1 = breeders surveyed
in year t), at exactly the data's surveyed years, so sampling gaps match (observation noise is absent in the model).
Output MASSFX_CAND2/bbs_lag.json + .md"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core

OUT = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2'; C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'
t00 = time.time(); log = lambda *s: print(f'[bbs {time.time() - t00:.0f}s]', *s, flush=True)
M = core.Model(); D = M.data
m = np.load(f'{C}/MAP.npz', allow_pickle=True); meta = np.load(f'{C}/meta.npz', allow_pickle=True)
lat, lon, years = meta['lat'], meta['lon'], meta['years']; rows, cols = meta['rows'], meta['cols']
Ny, Nx = np.asarray(D['land_mask']).shape
lidx = -np.ones(Ny * Nx, int); lidx[rows * Nx + cols] = np.arange(len(rows))
y = np.asarray(D['observed_results'], float); ridx = np.asarray(D['obs_obsroute_idx']); orow, ocol = np.asarray(D['obs_rows']), np.asarray(D['obs_cols'])
ti = np.asarray(D['obs_time_indices']); oyr = np.asarray(M.years)[ti]; ocell = lidx[orow * Nx + ocol]
ok = np.isfinite(y) & (ridx >= 0) & (ocell >= 0) & (oyr >= 1994) & (oyr <= 2025)


def occ_rule(e):
    lo, hi = int(e[:4]), int(e[5:]); ty = (years >= lo) & (years <= hi)
    return (m['mated'][ty].astype(np.float32) >= .5).mean(0) >= .5


cls = {}
for e in ('1994_2009', '2010_2025'):
    o = occ_rule(e); Cc = np.nan_to_num(m[f'C_{e}'], nan=-1.); lp = m[f'lampot_{e}']
    cls[e] = (o & (Cc > 1.05), o & (lp < 1))
SRC = cls['1994_2009'][0] & cls['2010_2025'][0]; SNK = cls['1994_2009'][1] & cls['2010_2025'][1] & ~SRC
Na = np.asarray(m['Na'], float)                                         # (T, N): end-of-year breeders

# ---- series per observer-route
series = {}
for r in np.unique(ridx[ok]):
    k = ok & (ridx == r); cells = np.unique(ocell[k])
    if len(cells) != 1:
        continue
    c = int(cells[0])
    if not (SRC[c] or SNK[c]):
        continue
    yy = oyr[k]; vv = y[k]; o = np.argsort(yy); yy, vv = yy[o], vv[o]
    _, u = np.unique(yy, return_index=True); yy, vv = yy[u], vv[u]
    if len(yy) < 10:
        continue
    series[int(r)] = dict(cell=c, years=yy, data=np.log(vv + 1.), model=np.log(Na[np.searchsorted(years, yy) - 1, c] + 1e-6))
log('series', len(series), 'source', sum(SRC[s['cell']] for s in series.values()), 'sink', sum(SNK[s['cell']] for s in series.values()))


def growth(s, kind):
    yy, v = s['years'], s[kind]; cons = np.diff(yy) == 1
    return {int(t): float(d) for t, d, c_ in zip(yy[1:], np.diff(v), cons) if c_}


xyz = np.stack([np.cos(np.radians(lat)) * np.cos(np.radians(lon)), np.cos(np.radians(lat)) * np.sin(np.radians(lon)), np.sin(np.radians(lat))], 1)
BANDS = [(0, 100), (100, 200), (200, 400), (400, 800)]; LAGS = [0, 1, 2, 3]
S_ids = [r for r, s in series.items() if SRC[s['cell']]]; K_ids = [r for r, s in series.items() if SNK[s['cell']]]


def pair_r(ga, gb, L):
    ts = [t for t in ga if (t + L) in gb]
    if len(ts) < 8:
        return None
    a = np.array([ga[t] for t in ts]); b = np.array([gb[t + L] for t in ts])
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def run(kind, rng):
    G = {r: growth(series[r], kind) for r in series}
    rec = []                                                             # (band, lag, dir, src_id, other_id, r)
    for sname, ids2 in (('src_to_sink', K_ids), ('src_to_src', S_ids)):
        for a in S_ids:
            ca = series[a]['cell']
            for b in ids2:
                cb = series[b]['cell']
                if cb == ca or a == b:
                    continue
                d = 6371. * np.arccos(np.clip(xyz[ca] @ xyz[cb], -1, 1))
                bi = next((i for i, (lo, hi) in enumerate(BANDS) if lo <= d < hi), None)
                if bi is None:
                    continue
                for L in LAGS:
                    r1 = pair_r(G[a], G[b], L)
                    if r1 is not None:
                        rec.append((bi, L, sname, a, b, r1))
                    if sname == 'src_to_sink' and L > 0:
                        r2 = pair_r(G[b], G[a], L)
                        if r2 is not None:
                            rec.append((bi, L, 'sink_to_src', a, b, r2))
    rec = np.array(rec, dtype=object)
    out = {}
    for bi, (lo, hi) in enumerate(BANDS):
        for L in LAGS:
            for dname in ('src_to_sink', 'sink_to_src', 'src_to_src'):
                sel = [x for x in rec if x[0] == bi and x[1] == L and x[2] == dname]
                if len(sel) < 20:
                    continue
                z = np.arctanh(np.clip([x[5] for x in sel], -.999, .999)); A_ = np.array([x[3] for x in sel]); B_ = np.array([x[4] for x in sel])
                boots = []
                ua, ub = np.unique(A_), np.unique(B_)
                for _ in range(200):
                    wa = dict(zip(ua, rng.multinomial(len(ua), np.ones(len(ua)) / len(ua))))
                    wb = dict(zip(ub, rng.multinomial(len(ub), np.ones(len(ub)) / len(ub))))
                    w = np.array([wa[a_] * wb[b_] for a_, b_ in zip(A_, B_)], float)
                    if w.sum() > 0:
                        boots.append(np.tanh((w * z).sum() / w.sum()))
                out[f'{lo}-{hi}|L{L}|{dname}'] = dict(pairs=len(sel), mean_r=float(np.tanh(z.mean())), q05=float(np.quantile(boots, .05)), q95=float(np.quantile(boots, .95)))
    return out


rng = np.random.default_rng(7)
res = dict(n_series=len(series), n_source_series=len(S_ids), n_sink_series=len(K_ids), data=run('data', rng), model=run('model', rng))
json.dump(res, open(f'{OUT}/bbs_lag.json', 'w'), indent=1)
md = ['# Lagged source -> sink correlation of BBS abundance changes (Tittler et al. 2006 design), 1994-2025; CAND2 classes, best fit (provisional)', '',
      f"{res['n_source_series']} observer-route series in stable strong-source cells, {res['n_sink_series']} in stable habitat-sink cells. Mean pair correlation (Fisher z), series-block bootstrap 90 %.", '',
      '| distance band (km) | lag (yr) | direction | data: pairs | data: mean r (90 %) | model: mean r (90 %) |', '|---|---|---|---|---|---|']
for k, v in res['data'].items():
    band, L, dn = k.split('|'); mv = res['model'].get(k)
    md.append(f"| {band} | {L[1:]} | {dn} | {v['pairs']} | {v['mean_r']:.3f} ({v['q05']:.3f}, {v['q95']:.3f}) | " + (f"{mv['mean_r']:.3f} ({mv['q05']:.3f}, {mv['q95']:.3f})" if mv else '') + ' |')
open(f'{OUT}/bbs_lag.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md)); log('BBSDONE')
