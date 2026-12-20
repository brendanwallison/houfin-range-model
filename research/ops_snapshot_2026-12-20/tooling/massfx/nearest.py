"""Mass-effect distance, step 1 (12-08): for every occupied sink cell, the great-circle distance to the nearest source cell.
CAND2 best fit (FINALFIG_CAND2/cache/MAP.npz). Provisional (no posterior).
Two sink definitions, side by side:
  habitat     sink = occupied and era-mean potential growth (Sa + Sj Fmax, disease-free) < 1   (Goel & Keitt's niche boundary is
              the potential-growth = 1 contour; this is the depth of occupied range beyond the niche)
              targets: (a) nearest OCCUPIED habitat source; (b) nearest habitat-source cell of any occupancy (the niche edge)
  contribution sink = occupied and Runge C < 1 (era, non-pulse years); target = nearest occupied cell with C >= 1
Occupied = era-mean breeders >= 1e-4 x the era's densest cell (finalfig definition). Distances between 54-km cell centres, so
the floor is one cell (~54 km for edge neighbours, ~76 km diagonal). Weights: cells and breeders (state the denominator).
Output: MASSFX_CAND2/nearest_<era>.json + figures/nearest_2010_2025.png"""
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache'
OUT = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2'; os.makedirs(f'{OUT}/figures', exist_ok=True)
m = np.load(f'{C}/MAP.npz', allow_pickle=True); meta = np.load(f'{C}/meta.npz', allow_pickle=True)
lat, lon, l1 = meta['lat'], meta['lon'], meta['l1']
R_E = 6371.0
xyz = np.stack([np.cos(np.radians(lat)) * np.cos(np.radians(lon)), np.cos(np.radians(lat)) * np.sin(np.radians(lon)), np.sin(np.radians(lat))], 1)
REG = {'GP': l1 == 9, 'ETF': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13])}
ERAS = ['1902_1950', '1951_1965', '1966_1993', '1994_2009', '2010_2025']
KM = {k: float(json.load(open('/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/numbers/ed8_learned_kernels_MAP.json'))['scalars'][k][0])
      for k in ('lk_mean_km_juv', 'lk_mean_km_ad', 'natk_mean_km_juv', 'natk_mean_km_ad', 'lk_gm_leaver_km_juv', 'lk_gm_leaver_km_ad')}


def nearest_km(src_mask, dst_mask):
    """great-circle km from each dst cell to the nearest src cell (chunked dot products; 4318 cells)."""
    S = xyz[src_mask]; D = xyz[dst_mask]
    if len(S) == 0:
        return np.full(len(D), np.nan)
    best = np.full(len(D), -2.0)
    for i in range(0, len(S), 1000):
        best = np.maximum(best, (D @ S[i:i + 1000].T).max(1))
    return R_E * np.arccos(np.clip(best, -1, 1))


def wq(v, w, qs):
    o = np.argsort(v); v, w = v[o], w[o]; c = np.cumsum(w) / w.sum()
    return [float(v[min(np.searchsorted(c, q), len(v) - 1)]) for q in qs]


def summ(d, w):
    if len(d) == 0:
        return None
    return dict(n_cells=int(len(d)), breeders=float(w.sum()),
                cell_q=[float(x) for x in np.quantile(d, [.1, .25, .5, .75, .9, 1.0])],
                breeder_q=wq(d, w, [.1, .25, .5, .75, .9, 1.0]),
                share_cells_le_1cell=float(np.mean(d <= 80)), share_breeders_le_1cell=float(w[d <= 80].sum() / w.sum()),
                share_cells_gt_juv_mean=float(np.mean(d > KM['lk_mean_km_juv'])),
                share_breeders_gt_juv_mean=float(w[d > KM['lk_mean_km_juv']].sum() / w.sum()))


res = {'kernel_km': KM}
for e in ERAS:
    occ = m[f'occ_{e}']; den = m[f'den_{e}']; lp = m[f'lampot_{e}']; Cc = m[f'C_{e}']
    hs = occ & (lp < 1); hsrc_occ = occ & (lp >= 1); hsrc_any = lp >= 1
    cs = occ & np.isfinite(Cc) & (Cc < 1); csrc = occ & np.isfinite(Cc) & (Cc >= 1)
    r = {'denominators': dict(land_cells=int(len(lat)), occupied_cells=int(occ.sum()), breeders=float(den[occ].sum()),
                              habitat_sink_cells=int(hs.sum()), habitat_sink_breeders=float(den[hs].sum()),
                              contribution_sink_cells=int(cs.sum()), contribution_sink_breeders=float(den[cs].sum()))}
    for name, smask, tmask in (('habitat_to_occupied_source', hs, hsrc_occ), ('habitat_to_niche_edge', hs, hsrc_any),
                               ('contribution_to_source', cs, csrc)):
        d = nearest_km(tmask, smask); w = den[smask]
        r[name] = {'ALL': summ(d, w)}
        for g, gm in REG.items():
            k = gm[smask]; r[name][g] = summ(d[k], w[k])
        r[name]['_d'] = d.tolist(); r[name]['_w'] = w.tolist(); r[name]['_reg'] = [next((g for g, gm in REG.items() if gm[i]), 'other') for i in np.where(smask)[0]]
    res[e] = r

json.dump({k: ({kk: ({g: v for g, v in vv.items() if not g.startswith('_')} if isinstance(vv, dict) else vv) for kk, vv in r.items()}
               if isinstance(r, dict) else r) for k, r in res.items()}, open(f'{OUT}/nearest.json', 'w'), indent=1)
np.savez_compressed(f'{OUT}/nearest_raw.npz', **{f'{e}__{n}__{f}': np.asarray(res[e][n][f'_{f}'])
                                                for e in ERAS for n in ('habitat_to_occupied_source', 'habitat_to_niche_edge', 'contribution_to_source') for f in ('d', 'w', 'reg')})

# ---- figure: 2010-2025, three panels (habitat sink -> nearest occupied habitat source; -> niche edge; contribution sink -> source)
e = '2010_2025'; bins = np.arange(0, 1100, 54) - 1
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=False)
cols = {'GP': '#c0712c', 'ETF': '#2d6a9f', 'West': '#6b8e23'}
titles = {'habitat_to_occupied_source': 'Habitat sink to nearest occupied habitat source',
          'habitat_to_niche_edge': 'Habitat sink to nearest cell with growth >= 1',
          'contribution_to_source': 'Contribution sink to nearest contribution source'}
for a, n in zip(ax, titles):
    d = np.asarray(res[e][n]['_d']); w = np.asarray(res[e][n]['_w']); rg = np.asarray(res[e][n]['_reg'])
    bottom = np.zeros(len(bins) - 1)
    for g in ('GP', 'ETF', 'West'):
        h, _ = np.histogram(d[rg == g], bins=bins, weights=w[rg == g] / w.sum())
        a.bar(bins[:-1], h, width=np.diff(bins) - 2, bottom=bottom, align='edge', color=cols[g], label=g); bottom += h
    for k, ls, lab in (('natk_mean_km_juv', ':', 'native juv. mean'), ('lk_mean_km_ad', '--', 'introduced adult mean'),
                       ('lk_mean_km_juv', '-', 'introduced juv. mean')):
        a.axvline(KM[k], color='0.25', ls=ls, lw=1); a.text(KM[k] + 6, a.get_ylim()[1] * .02, f'{lab} {KM[k]:.0f} km', rotation=90, fontsize=7, va='bottom', color='0.25')
    a.set_title(titles[n], fontsize=9); a.set_xlabel('Distance (km, cell centres)'); a.set_xlim(0, 1000)
    s = res[e][n]['ALL']; a.text(.97, .95, f"{s['n_cells']} cells\nmedian {s['breeder_q'][2]:.0f} km (breeder-wt.)\n90% {s['breeder_q'][4]:.0f} km", transform=a.transAxes, ha='right', va='top', fontsize=7)
ax[0].set_ylabel("Share of the sink's breeders"); ax[0].legend(frameon=False, fontsize=8)
fig.suptitle('Occupied sinks, 2010-2025, best fit (provisional)', fontsize=10); fig.tight_layout()
fig.savefig(f'{OUT}/figures/nearest_2010_2025.png', dpi=150)
for e in ERAS:
    print(e, json.dumps(res[e]['denominators']))
    for n in ('habitat_to_occupied_source', 'habitat_to_niche_edge', 'contribution_to_source'):
        for g in ('ALL', 'GP', 'ETF', 'West'):
            s = res[e][n][g]
            if s:
                print(f"  {n:28s} {g:5s} cells {s['n_cells']:4d}  cell q10/50/90/max {s['cell_q'][0]:.0f}/{s['cell_q'][2]:.0f}/{s['cell_q'][4]:.0f}/{s['cell_q'][5]:.0f}"
                      f"  breeder q50/90 {s['breeder_q'][2]:.0f}/{s['breeder_q'][4]:.0f}  <=1 cell {s['share_breeders_le_1cell']:.2f}  >juv mean {s['share_breeders_gt_juv_mean']:.2f}")
