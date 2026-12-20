"""Share of 2010-25 habitat-sink breeders (and cells) within one cell (8-neighbour) of a source. CAND2 MAP cache."""
import numpy as np
from scipy import ndimage
base = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache/'
z = np.load(base + 'MAP.npz', allow_pickle=True); m = np.load(base + 'meta.npz', allow_pickle=True)
H, W = m['shape']; rows = m['rows']; cols = m['cols']; l1 = m['l1']
era = '2010_2025'
lp = z['lampot_' + era]; C = z['C_' + era]; den = z['den_' + era]; occ = z['occ_' + era]
sink = occ & (lp < 1)
regions = {'All': np.ones_like(l1, bool), 'GP': l1 == 9, 'ETF': l1 == 8,
           'West': np.isin(l1, [6, 7, 10, 11, 12, 13])}
for thr in [1.0, 1.05]:
    src = occ & (C > thr) & (lp >= 1)
    g = np.zeros((H, W), bool); g[rows[src], cols[src]] = True
    d = ndimage.distance_transform_cdt(~g, metric='chessboard')[rows, cols]  # cells, Chebyshev
    for name, r in regions.items():
        s = sink & r
        w = den[s]
        for k in [0, 1, 2, 3]:
            pass
        within1 = d[s] <= 1
        print(f"source C>{thr} {name:4s}: habitat-sink cells {s.sum():4d}; within 1 cell of a source: cells {within1.mean():.2f}, breeders {w[within1].sum()/w.sum():.2f}; "
              f"within 2: breeders {w[d[s]<=2].sum()/w.sum():.2f}; median dist (cells) {np.median(d[s]):.0f}, breeder-wtd 90th pct {np.quantile(np.repeat(d[s], 1), 0.9):.0f}")
