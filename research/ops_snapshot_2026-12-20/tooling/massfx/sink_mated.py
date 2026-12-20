"""sink_mated.py (12-09, error owned: occupancy rule). Sink shares under the user's rule (CONSIDERATIONS 'Source-sink reach', 11-17):
OCCUPIED in an era = mated fraction A(B) >= .5 (runtime clumped per-capita form) in >= half of the era's years; vs the unapproved rule
(era-mean breeders >= 1e-4 x the densest cell). Habitat sink = era-mean potential growth < 1. Columns: occupied cells, OCC/land,
share of occupied, share of breeders (era-mean breeders), and ALL/land (every cell with potential growth < 1, labelled separately)."""
import json, sys, numpy as np
C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache/'
lab = sys.argv[1] if len(sys.argv) > 1 else 'MAP'
meta = np.load(C + 'meta.npz', allow_pickle=True); l1 = meta['l1']; yrs = np.asarray(meta['years']).astype(int)
z = np.load(C + lab + '.npz', allow_pickle=True); mated = np.asarray(z['mated'], float)
REG = {'GP': l1 == 9, 'ETF': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13]), 'All': np.ones_like(l1, bool)}
ERAS = ['1902_1950', '1951_1965', '1966_1993', '1994_2009', '2010_2025']
out = {}
for e in ERAS:
    y0, y1 = map(int, e.split('_')); tt = (yrs >= y0) & (yrs <= y1)
    lp = z[f'lampot_{e}']; den = z[f'den_{e}']; s = lp < 1
    rules = {'mated': (mated[tt] >= .5).mean(0) >= .5, '1e-4': den >= 1e-4 * den.max()}
    out[e] = {}
    for rn, occ in rules.items():
        out[e][rn] = {}
        for r, m in REG.items():
            o = occ & m
            out[e][rn][r] = dict(occupied=int(o.sum()), land=int(m.sum()), occ_over_land=float(o.sum() / m.sum()), OCC_sink_over_land=float((s & o).sum() / m.sum()),
                                 sink_of_occupied=float((s & o).sum() / max(o.sum(), 1)), sink_of_breeders=float(den[s & o].sum() / max(den[o].sum(), 1e-300)),
                                 ALL_sink_over_land=float((s & m).sum() / m.sum()))
    print(e)
    for r in REG:
        a, b = out[e]['mated'][r], out[e]['1e-4'][r]
        print(f"  {r:4s} occupied {a['occupied']:4d} (1e-4 rule {b['occupied']:4d}) | OCC/land {a['OCC_sink_over_land']:.3f} ({b['OCC_sink_over_land']:.3f}) | of occupied {a['sink_of_occupied']:.3f} ({b['sink_of_occupied']:.3f}) | of breeders {a['sink_of_breeders']:.3f} ({b['sink_of_breeders']:.3f}) | ALL/land {a['ALL_sink_over_land']:.3f}")
json.dump(out, open(f'/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/sink_mated_{lab}.json', 'w'), indent=1)
