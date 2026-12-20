"""G13 lambda inflation (CONSIDERATIONS): change in potential growth (era-mean lampot, disease-free Sa + Sj Fmax) through time,
FIXED cells, equal weights. Regions CEC Level I: ETF 8 (= 'East' here, all Eastern Temperate Forest), GP 9, West 6,7,10-13.
Cell sets: (a) all land cells of the region; (b) cells occupied in 2010-25 (same set for every era and model, from the locked model)."""
import sys, numpy as np
sys.path.insert(0, '/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/finalfig_lean'); import occ_rule as OR
C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache/'
meta = np.load(C + 'meta.npz', allow_pickle=True); l1 = meta['l1']; yrs = np.asarray(meta['years']).astype(int)
REG = {'ETF': l1 == 8, 'GP': l1 == 9, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13])}
ERAS = ['1902_1950', '1951_1965', '1966_1993', '1994_2009', '2010_2025']
FITS = [a.split('=', 1) for a in sys.argv[1:]]
ref = np.load(C + FITS[1][0] + '.npz', allow_pickle=True)
occ25 = OR.occupied(np.asarray(ref['mated'], float), (yrs >= 2010) & (yrs <= 2025))
for setname, extra in [('all land cells', None), ('cells occupied 2010-25 (locked model)', occ25)]:
    print(f'== median era-mean potential growth over {setname}; swing = 1966-93 / 1902-50 and 2010-25 / 1902-50')
    for r, m in REG.items():
        mm = m if extra is None else (m & extra)
        for lab, name in FITS:
            z = np.load(C + lab + '.npz', allow_pickle=True)
            med = [float(np.median(z[f'lampot_{e}'][mm])) for e in ERAS]
            print(f'  {r:4s} {name:30s} ' + ' '.join(f'{v:.3f}' for v in med) + f'  | x{med[2] / med[0]:.3f}  x{med[4] / med[0]:.3f}  (n {int(mm.sum())})')
