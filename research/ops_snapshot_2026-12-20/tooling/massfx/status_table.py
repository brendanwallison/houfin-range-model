import json, numpy as np, sys
sys.path.insert(0, '/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/finalfig_lean'); import occ_rule as OR
C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache/'
meta = np.load(C + 'meta.npz', allow_pickle=True); l1 = meta['l1']; yrs = np.asarray(meta['years']).astype(int)
REG = {'GP': l1 == 9, 'ETF': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13])}
FITS = [('MAP', 'CAND2 (paper)'), ('KA_NB2_F', 'NB2'), ('KA_MV_F', 'NB2 + MV'), ('KA_MVA1B1_F', 'CANDIDATE NB2+MV+A1+B1')]
for e in ('1966_1993', '2010_2025'):
    y0, y1 = map(int, e.split('_')); tt = (yrs >= y0) & (yrs <= y1)
    print('==', e, ' habitat sinks: OCC/land | of occupied | of breeders || occupied cells | C<1 occupied / breeders | median lampot (land) | resident share')
    for r, m in REG.items():
        for lab, name in FITS:
            z = np.load(C + lab + '.npz', allow_pickle=True)
            occ = OR.occupied(np.asarray(z['mated'], float), tt); lp = z[f'lampot_{e}']; den = z[f'den_{e}']; Cc = np.nan_to_num(z[f'C_{e}'], nan=-1); s = lp < 1; o = occ & m
            rf = z['res_frac'][tt].mean(0); rs = float((rf[o] * den[o]).sum() / den[o].sum())
            print(f'  {r:4s} {name:33s} {(s&o).sum()/m.sum():.3f} | {(s&o).sum()/o.sum():.3f} | {den[s&o].sum()/den[o].sum():.3f} || {o.sum():4d} | {((Cc<1)&o).sum()/o.sum():.3f} / {den[(Cc<1)&o].sum()/den[o].sum():.3f} | {np.median(lp[m]):.3f} | {rs:.3f}')
