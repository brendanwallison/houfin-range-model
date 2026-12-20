"""12-15 Great Plains vital-rate direction: corrected vs preview checkpoints (step 70). Era means of Sa, Sj, Fmax, potential growth
Sa+Sj*Fmax, averaged over (A) all GP land cells, (B) occupied GP cells, (C) breeder-weighted. Occupied = era-mean breeders >= 1e-4 x densest."""
import numpy as np, os
O = '/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR'; g = np.load('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/ro/dump_rfship.npz')
l1, rows, cols = g['l1'], g['rows'], g['cols']
REG = {'GP': [9], 'ETF': [8], 'West': [6, 7, 10, 11, 12, 13]}
ERAS = [(1951, 1965), (1966, 1993), (1994, 2009), (2010, 2025)]
def load(t):
    d = np.load(f'{O}/vital_vit_{t}.npz'); T = d['Sa_flat'].shape[0]
    Sa, Sj, F = (d[k].reshape(T, -1) for k in ('Sa_flat', 'Sj_flat', 'Fmax_flat')); assert Sa.shape[1] == l1.size, (Sa.shape, l1.size)
    Na = d['Na_grid'][:, rows, cols]; return dict(Sa=Sa, Sj=Sj, F=F, lam=Sa + Sj * F, Na=Na)
def tab(D, reg):
    out = {}; m = np.isin(l1, REG[reg])
    for y0, y1 in ERAS:
        sl = slice(y0 - 1902, y1 - 1902 + 1); n = D['Na'][sl].mean(0); occ = m & (n >= 1e-4 * n.max())
        for k in ('Sa', 'Sj', 'F', 'lam'):
            v = D[k][sl].mean(0); out[(y0, k)] = (v[m].mean(), v[occ].mean(), (v[occ] * n[occ]).sum() / n[occ].sum())
    return out
pairs = [('mixF', 'corr'), ('nshapeF', 'corr'), ('bothF', 'both0'), ('bothF', 'corr')]
D = {t: load(t) for t in {x for p in pairs for x in p} if os.path.exists(f'{O}/vital_vit_{t}.npz')}
for reg in ['GP', 'ETF', 'West']:
    print(f'\n== {reg}: value at base, then change (arm - base) in thousandths; A all land | B occupied | C breeder-weighted')
    for a, b in pairs:
        if a not in D or b not in D: continue
        ta, tb = tab(D[a], reg), tab(D[b], reg)
        for (y0, y1) in ERAS:
            line = f'{a:6s} vs {b:5s} {y0}-{y1}'
            for k in ('Sa', 'Sj', 'F', 'lam'):
                line += f' | {k} ' + ' '.join(f'{tb[(y0,k)][i]:.3f}{1000*(ta[(y0,k)][i]-tb[(y0,k)][i]):+.1f}' for i in range(3))
            print(line)
