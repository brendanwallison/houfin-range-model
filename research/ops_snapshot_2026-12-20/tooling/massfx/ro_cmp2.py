import numpy as np
C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache/'
meta = np.load(C + 'meta.npz', allow_pickle=True); l1 = meta['l1']
Z = {l: np.load(C + l + '.npz', allow_pickle=True) for l in ('KA_F', 'KA_B1_F')}
print([k for k in Z['KA_F'].files if not k.startswith('arr')][:80])
REG = {'GP': l1 == 9, 'ETF': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13])}
for e in ('1902_1950', '1966_1993', '1994_2009', '2010_2025'):
    for l, z in Z.items():
        lp = z[f'lampot_{e}']; den = z[f'den_{e}']; Cc = np.nan_to_num(z[f'C_{e}'], nan=-1); occ = den >= 1e-4 * den.max()
        s = lp < 1
        out = []
        for r, rm in REG.items():
            o = occ & rm
            out.append(f"{r} lp {np.median(lp[rm]):.3f} sinks {(s & rm).mean():.2f}/{(s & o).sum() / o.sum():.2f}/{den[s & o].sum() / den[o].sum():.3f} C<1 occ {((Cc < 1) & o).sum() / o.sum():.2f}")
        print(e, f'{l:8s}', ' | '.join(out))
    print()
