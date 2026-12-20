import numpy as np, json
C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache/'
meta = np.load(C + 'meta.npz', allow_pickle=True); l1 = meta['l1']
Z = {l: np.load(C + l + '.npz', allow_pickle=True) for l in ('KA_F', 'KA_B1_F', 'KA_A1A7B1_F')}
REG = {'GP': l1 == 9, 'ETF': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13]), 'All': np.ones_like(l1, bool)}
for e in ('1966_1993', '2010_2025'):
    print('==', e, '  sinks: all-land / occupied / breeders | C<1 occupied cells / breeders | median lampot | med C occ | resident share (breeder-wt)')
    for r, rm in REG.items():
        for l, z in Z.items():
            lp = z[f'lampot_{e}']; den = z[f'den_{e}']; Cc = np.nan_to_num(z[f'C_{e}'], nan=-1); occ = np.asarray(z[f'occ_{e}']).astype(bool); o = occ & rm; s = lp < 1
            rf = z['res_frac']; yrs = np.asarray(meta['years']); y0, y1 = map(int, e.split('_')); tt = (yrs >= y0) & (yrs <= y1)
            rs = float((rf[tt].mean(0)[o] * den[o]).sum() / den[o].sum()) if rf.ndim == 2 else float('nan')
            print(f'  {r:4s} {l:8s} {(s & rm).sum() / rm.sum():.3f}/{(s & o).sum() / o.sum():.3f}/{den[s & o].sum() / den[o].sum():.3f} | {((Cc < 1) & o).sum() / o.sum():.3f}/{den[(Cc < 1) & o].sum() / den[o].sum():.3f} | {np.median(lp[rm]):.3f} | {np.median(Cc[o]):.3f} | {rs:.3f} | occ {o.sum()} breeders {den[o].sum():.1f}')
sa = {l: json.loads(str(z['scalars'])) for l, z in Z.items()}
for k in ('adult_res_rho', 'native_leave_juv', 'native_leave_ad', 'else_leave_juv', 'else_leave_ad', 'lk_gm_leaver_km_juv', 'lk_gm_leaver_km_ad'):
    print(k, {l: round(sa[l].get(k, float('nan')), 4) for l in sa})
print('res_frac shape', Z['KA_F']['res_frac'].shape)
