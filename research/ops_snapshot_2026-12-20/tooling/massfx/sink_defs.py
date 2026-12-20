import numpy as np
C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache/'
meta = np.load(C + 'meta.npz', allow_pickle=True); l1 = meta['l1']
REG = {'GP': l1 == 9, 'ETF': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13]), 'All': np.ones_like(l1, bool)}
e = '2010_2025'
for lab in ('MAP', 'KA_F', 'KA_A1A7B1_F'):
    z = np.load(C + lab + '.npz', allow_pickle=True); lp = z[f'lampot_{e}']; den = z[f'den_{e}']; occ = np.asarray(z[f'occ_{e}']).astype(bool); s = lp < 1
    print(lab)
    for r, m in REG.items():
        o = occ & m
        print(f'  {r:4s} land cells {m.sum():4d} occupied {o.sum():4d} | ALL sink cells / land {(s & m).sum() / m.sum():.3f} | OCCUPIED sink cells / land {(s & o).sum() / m.sum():.3f} | / occupied {(s & o).sum() / o.sum():.3f} | breeders {den[s & o].sum() / den[o].sum():.3f}')
