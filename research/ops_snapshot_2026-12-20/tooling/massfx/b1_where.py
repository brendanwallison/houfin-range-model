import numpy as np
SB = '/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/'
a = np.load(SB + 'bbs_rows2_KA_B1cc_F.npz'); b = np.load(SB + 'bbs_rows2_KA_F.npz'); h = np.load(SB + 'held_mask_KA_HO.npz')
assert np.array_equal(a['orow'], h['orow']) and np.array_equal(a['ocol'], h['ocol'])
held = h['held']; trn = a['trn'] & b['trn']
d = a['rnll'] - b['rnll']; yr = a['year']
dr = a['route_term'] - b['route_term']
print('B1 (4,500 it) minus corrected base, exact Laplace BBS rows (route mode) + route terms: total %+.1f (rows %+.1f, routes %+.1f)' % (d.sum() + dr.sum(), d.sum(), dr.sum()))
for nm, m in (('rows withheld in the HO fits', trn & held), ('rows used by both F and HO fits', trn & ~held)):
    print(f'  {nm}: n {int(m.sum())}, delta {d[m].sum():+.1f} (per 1,000 rows {1000 * d[m].sum() / max(m.sum(), 1):+.2f})')
    for y0, y1 in ((1966, 1993), (1994, 2009), (2010, 2020), (2021, 2025)):
        mm = m & (yr >= y0) & (yr <= y1); print(f'     {y0}-{y1}: n {int(mm.sum()):6d} delta {d[mm].sum():+7.1f}')
