import numpy as np, glob, os
cands = glob.glob('/work/07980/bwa386/ls6/houfin/processed/grid54/nestwatch/nests_hofi_v6.npz')
print(cands)
z = dict(np.load(cands[0]))
print(z['model_first_year'], z['t_idx'].max())
cnt = (z['outcome'] == 1) & (z['fledged'] >= 1)
keep = (z['year'] >= 1902) & (z['year'] <= 2025) & (z['precision'] <= 1) & ((z['has_exp'] == 1) | cnt) & (z['t_idx'] >= 0)
z = {k: (v[keep] if np.ndim(v) and v.shape[0] == keep.shape[0] else v) for k, v in z.items()}
cnt = (z['outcome'] == 1) & (z['fledged'] >= 1); ex = z['has_exp'] == 1
cols = {"building": z["substrate"] == 1, "nestbox": z["substrate"] == 2, "other_artificial": z["substrate"] == 3, "substrate_unknown": z["substrate"] == 4, "card": z["source"] == 1}
print('n kept', keep.sum(), 'count rows', cnt.sum(), 'exp rows', ex.sum(), 't_idx max kept', z['t_idx'].max())
for c, v in cols.items():
    print(c, 'all', int(v.sum()), 'count rows', int((v & cnt).sum()), 'exposure rows', int((v & ex).sum()))
