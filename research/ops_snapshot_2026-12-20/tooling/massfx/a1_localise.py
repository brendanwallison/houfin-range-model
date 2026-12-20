import json, numpy as np
S = '/mnt/e/Datasets/houfin/grid54/sandbox/'
a = np.load(S + 'SCREEN/bbs_rows2_KA_A1_F.npz'); b = np.load(S + 'SCREEN/bbs_rows2_KA_F.npz')
meta = np.load(S + 'FINALFIG_CAND2/cache/meta.npz', allow_pickle=True); L2 = json.loads(str(meta['l2meta']))
rows, cols = meta['rows'], meta['cols']; cell = -np.ones((rows.max() + 1, cols.max() + 1), int); cell[rows, cols] = np.arange(len(rows))
c = cell[a['orow'], a['ocol']]; yr = a['year']; trn = a['trn']
cls = np.load(S + 'MASSFX_CAND2/sink_table_classes_v3.npz')
d_row = a['rnll'] - b['rnll']; d0 = a['rnll0'] - b['rnll0']; d_route = a['route_term'] - b['route_term']
print('totals: laplace rows %+.2f route %+.2f all %+.2f | eps0 rows %+.2f' % (d_row.sum(), d_route.sum(), d_row.sum() + d_route.sum(), d0.sum()))
ERA = [('1966-93', 1966, 1993, '1966_1993'), ('1994-2009', 1994, 2009, '1994_2009'), ('2010-19', 2010, 2019, '2010_2025'), ('2020-25', 2020, 2025, '2010_2025')]
l1 = meta['l1'][np.maximum(c, 0)]; l2 = meta['l2'][np.maximum(c, 0)]
RG = {'GP': l1 == 9, 'ETF': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13]), 'other': ~np.isin(l1, [6, 7, 8, 9, 10, 11, 12, 13])}
print('row-level delta (Laplace rows at route mode) by L1 x era, and in brackets eps0:')
for en, y0, y1, ek in ERA:
    t = trn & (yr >= y0) & (yr <= y1) & (c >= 0)
    print(f'  {en:9s}', ' '.join(f'{r} {d_row[t & m].sum():+6.2f} [{d0[t & m].sum():+6.2f}]' for r, m in RG.items()), f'| all {d_row[t].sum():+6.2f}')
print('by v3 class x era (Laplace rows):')
for en, y0, y1, ek in ERA:
    t = trn & (yr >= y0) & (yr <= y1) & (c >= 0); out = []
    for k in ('habitat sink', 'pseudo-sink', 'mate-limited true sink', 'source'):
        m = cls[f'{ek}|{k}'][np.maximum(c, 0)]; out.append(f'{k.split()[0][:7]} {d_row[t & m].sum():+6.2f} (n {int((t & m).sum())})')
    m_un = ~np.any([cls[f'{ek}|{k}'][np.maximum(c, 0)] for k in ('habitat sink', 'pseudo-sink', 'mate-limited true sink', 'source')], 0)
    out.append(f'unocc/other {d_row[t & m_un].sum():+6.2f}')
    print(f'  {en:9s}', ' | '.join(out))
print('top L2 (all eras):')
t = trn & (c >= 0); u = np.unique(l2[t]); v = sorted(((d_row[t & (l2 == k)].sum(), k) for k in u), key=lambda z: -abs(z[0]))[:8]
for s, k in v: print(f'   {L2.get(str(int(k)), {}).get("code", k)} {L2.get(str(int(k)), {}).get("name", "")[:30]:30s} {s:+6.2f}')
mu_r = a['mu'] / np.maximum(b['mu'], 1e-12)
print('expected-count ratio A1/KA (rows): median %.4f, 5-95%% %.4f-%.4f' % (np.median(mu_r[t]), *np.quantile(mu_r[t], [.05, .95])))
