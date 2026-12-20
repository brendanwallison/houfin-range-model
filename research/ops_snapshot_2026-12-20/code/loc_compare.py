"""loc_compare.py DIR base other: era x ecoregion change from per-label rows saved by localize.py (separate processes)."""
import sys, numpy as np
D, a, b = sys.argv[1:4]; A = np.load(f'{D}/rows_{a}.npz'); B = np.load(f'{D}/rows_{b}.npz')
REG = {9: 'Great Plains', 8: 'E Temperate Forests', 10: 'N American Deserts', 6: 'NW Forested Mtns', 13: 'S Semiarid Highlands',
       12: 'Temperate Sierras', 11: 'Mediterranean Calif', 7: 'Marine W Coast'}
db, da = B['bbs'] - A['bbs'], B['absn'] - A['absn']
print(f'{b} - {a}: BBS training rows (conditional) total {db.sum():+.1f} (abs levels {A["bbs"].sum():.1f} / {B["bbs"].sum():.1f}); absences {da.sum():+.1f} ({A["absn"].sum():.2f} / {B["absn"].sum():.2f})')
for code, nm in REG.items():
    m = A['eco'] == code; ma = A['aeco'] == code
    print(f'  {nm:22s} BBS ' + ' '.join(f'{e} {db[m & (A["bera"] == i)].sum():+7.1f}' for i, e in enumerate(['66-93', '94-20', '21-25'])) +
          f' | absences ' + ' '.join(f'{e} {da[ma & (A["aera"] == i)].sum():+6.1f}' for i, e in enumerate(['02-50', '51-93', '94-25'])))
