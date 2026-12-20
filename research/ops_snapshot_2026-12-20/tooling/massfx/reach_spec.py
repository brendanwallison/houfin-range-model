"""Occupied-sink reach vs dispersal distance, to the user's 2026-11-17 specification (CONSIDERATIONS 'Source-sink reach beyond
dispersal distance'; = scratchpad/postpk/ssreach.py ported to CAND2). CAND2 best fit (FINALFIG_CAND2/cache/MAP.npz); provisional.
Occupied (both sinks and sources) = mated fraction >= .5 (density >= Allee n50) in >= half the era's years.
Sink definitions (sources = the complement among occupied cells unless stated):
  pot     potential growth (Sa + Sj Fmax, disease-free) < 1          sources: potential growth >= 1
  C       Runge contribution C < 1                                    sources: C >= 1
  C95     C < .95                                                     sources: C > 1.05 (strong)
  loc     local lambda (lamloc: breeders replaced per breeder if no bird moved, realised density) < 1   sources: >= 1
  pseudo  C < 1 but potential growth >= 1 (pseudo-sink: a source at low density)   sources: C >= 1
  true    C < 1 and potential growth < 1                              sources: C >= 1
Distance = great-circle km between 54-km cell centres to the nearest occupied source anywhere.
Yardsticks per age and kernel set (native / introduced), from the learned distance-bin masses (bin 0 = own cell, distance 0):
  movers mean     mean distance of birds that enter the kernel (own-cell landings count 0)
  leaving mean    mean over birds that land outside their own cell
  all-birds mean  leaving probability x movers mean (birds that never enter the kernel count 0)
Reported per region (CEC Level I GP / ETF / West, and Level II): share of occupied breeders in occupied sinks; breeder-weighted
q50 / q90 / q95 and max of nearest-source distance; share of sink breeders beyond 1x and 2x each yardstick. Denominators
side by side (land cells, occupied cells, breeders). Output MASSFX_CAND2/reach_spec.json + reach_spec.md"""
import json
import numpy as np

C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'; OUT = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2'
m = np.load(f'{C}/MAP.npz', allow_pickle=True); meta = np.load(f'{C}/meta.npz', allow_pickle=True)
lat, lon, l1, l2, years, edges = meta['lat'], meta['lon'], meta['l1'], meta['l2'], meta['years'], meta['kd_edges']
l2meta = json.loads(str(meta['l2meta'])) if 'l2meta' in meta.files else {}
K8 = json.load(open('/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/numbers/ed8_learned_kernels_MAP.json'))['scalars']
R_E = 6371.0
xyz = np.stack([np.cos(np.radians(lat)) * np.cos(np.radians(lon)), np.cos(np.radians(lat)) * np.sin(np.radians(lon)), np.sin(np.radians(lat))], 1)
c = .5 * (edges[1:] + edges[:-1]); c[0] = 0.0
leave = {('juv', 'intro'): K8['else_leave_juv'][0], ('ad', 'intro'): K8['else_leave_ad'][0],
         ('juv', 'native'): K8['native_leave_juv'][0], ('ad', 'native'): K8['native_leave_ad'][0]}
Y = {}
for (age, ks), key in ((('juv', 'intro'), 'kd_juv'), (('ad', 'intro'), 'kd_ad'), (('juv', 'native'), 'kd_juv_nat'), (('ad', 'native'), 'kd_ad_nat')):
    kd = m[key] / m[key].sum(); mm = float((kd * c).sum())
    Y[f'{age}_{ks}_movers'] = mm; Y[f'{age}_{ks}_leaving'] = float((kd[1:] * c[1:]).sum() / kd[1:].sum())
    Y[f'{age}_{ks}_allbirds'] = leave[(age, ks)] * mm
REG = {'GP': l1 == 9, 'ETF': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13])}
ERAS = ['1902_1950', '1951_1965', '1966_1993', '1994_2009', '2010_2025']
mated = m['mated'].astype(np.float32)


def nearest_km(src, dst):
    S = xyz[src]; Dd = xyz[dst]
    if len(S) == 0 or len(Dd) == 0:
        return np.full(len(Dd), np.nan)
    best = np.full(len(Dd), -2.0)
    for i in range(0, len(S), 1000):
        best = np.maximum(best, (Dd @ S[i:i + 1000].T).max(1))
    return R_E * np.arccos(np.clip(best, -1, 1))


def wq(v, w, q):
    o = np.argsort(v); v, w = v[o], w[o]; cw = np.cumsum(w) / w.sum()
    return float(v[min(np.searchsorted(cw, q), len(v) - 1)])


res = {'yardsticks_km': Y}; lines = []
for e in ERAS:
    lo, hi = (int(x) for x in e.split('_')); ty = (years >= lo) & (years <= hi)
    occ = (mated[ty] >= .5).mean(0) >= .5
    N = m[f'den_{e}'].astype(np.float64); lp = m[f'lampot_{e}']; Cc = m[f'C_{e}']; ll = m[f'lamloc_{e}']
    fin = np.isfinite(Cc)
    defs = {'pot': (lp < 1, lp >= 1), 'C': (fin & (Cc < 1), fin & (Cc >= 1)), 'C95': (fin & (Cc < .95), fin & (Cc > 1.05)),
            'loc': (np.isfinite(ll) & (ll < 1), np.isfinite(ll) & (ll >= 1)),
            'pseudo': (fin & (Cc < 1) & (lp >= 1), fin & (Cc >= 1)), 'true': (fin & (Cc < 1) & (lp < 1), fin & (Cc >= 1))}
    r = {'denominators': dict(land_cells=int(len(lat)), occupied_cells=int(occ.sum()), occupied_breeders=float(N[occ].sum()))}
    for dn, (sk, sr) in defs.items():
        sink = occ & sk; src = occ & sr
        d = nearest_km(src, sink); w = N[sink]; r[dn] = {}
        groups = {'ALL': np.ones(sink.sum(), bool), **{g: gm[sink] for g, gm in REG.items()}}
        for l2c in np.unique(l2[sink]):
            groups[f'L2_{l2c}'] = l2[sink] == l2c
        for g, k in groups.items():
            regocc = occ & (np.ones_like(occ) if g == 'ALL' else (REG[g] if g in REG else (l2 == int(g[3:]))))
            if k.sum() == 0:
                continue
            dd, ww = d[k], w[k]; ok = np.isfinite(dd)
            if ok.sum() == 0:
                r[dn][g] = dict(sink_cells=int(k.sum()), note='no occupied source anywhere'); continue
            dd, ww = dd[ok], ww[ok]
            b = dict(sink_cells=int(k.sum()), occupied_cells=int(regocc.sum()), share_occupied_cells=float(k.sum() / max(regocc.sum(), 1)),
                     share_occupied_breeders=float(ww.sum() / max(N[regocc].sum(), 1e-30)),
                     q50=wq(dd, ww, .5), q90=wq(dd, ww, .9), q95=wq(dd, ww, .95), max=float(dd.max()))
            for yk, yv in Y.items():
                b[f'beyond_1x_{yk}'] = float(ww[dd > yv].sum() / ww.sum()); b[f'beyond_2x_{yk}'] = float(ww[dd > 2 * yv].sum() / ww.sum())
            r[dn][g] = b
    res[e] = r
json.dump(res, open(f'{OUT}/reach_spec.json', 'w'), indent=1)
P = lambda x: f'{x:.0%}'
md = ['# Occupied-sink reach vs dispersal distance (CAND2 best fit, provisional; 11-17 specification)', '',
      'Yardsticks (km): ' + ', '.join(f'{k} {v:.0f}' for k, v in Y.items()), '',
      '| era | sink def | region | sink cells / occupied cells | share of occupied breeders in sinks | nearest source q50 / q90 / q95 / max (km) | beyond 1x juv intro movers | beyond 2x | beyond 1x adult intro movers | beyond 1x juv native movers |',
      '|---|---|---|---|---|---|---|---|---|---|']
for e in ERAS:
    for dn in ('pot', 'C', 'C95', 'loc', 'pseudo', 'true'):
        for g in ('ALL', 'GP', 'ETF', 'West'):
            b = res[e][dn].get(g)
            if not b or 'q50' not in b:
                continue
            md.append(f"| {e.replace('_', '-')} | {dn} | {g} | {b['sink_cells']} / {b['occupied_cells']} | {P(b['share_occupied_breeders'])} | {b['q50']:.0f} / {b['q90']:.0f} / {b['q95']:.0f} / {b['max']:.0f} | "
                      f"{P(b['beyond_1x_juv_intro_movers'])} | {P(b['beyond_2x_juv_intro_movers'])} | {P(b['beyond_1x_ad_intro_movers'])} | {P(b['beyond_1x_juv_native_movers'])} |")
open(f'{OUT}/reach_spec.md', 'w').write('\n'.join(md) + '\n'); print('\n'.join(md[:3])); print(len(md))
for e in ERAS:
    print(e, res[e]['denominators'])
    for dn in ('pot', 'C', 'C95', 'loc', 'pseudo', 'true'):
        b = res[e][dn].get('ALL', {})
        if 'q50' in b:
            print(f"  {dn:6s} sinks {b['sink_cells']:4d}/{b['occupied_cells']} breeders {b['share_occupied_breeders']:.2f}  q50/90/95/max {b['q50']:.0f}/{b['q90']:.0f}/{b['q95']:.0f}/{b['max']:.0f}  >1x juv movers {b['beyond_1x_juv_intro_movers']:.2f}  >1x ad movers {b['beyond_1x_ad_intro_movers']:.2f}  >1x juv allbirds {b['beyond_1x_juv_intro_allbirds']:.2f}")
