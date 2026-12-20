import glob, json, numpy as np
L = '/mnt/e/Datasets/houfin/grid54/sandbox/SMC_CAND2_PROV/cache/s15/'
meta = np.load('/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache/meta.npz', allow_pickle=True); l1 = meta['l1']
REG = {'GP': l1 == 9, 'ETF': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13]), 'All': np.ones_like(l1, bool)}
e = '2010_2025'
def shares(f):
    z = np.load(f, allow_pickle=True); lp = z[f'lampot_{e}']; den = z[f'Na_{e}']; occ = np.asarray(z[f'occ_{e}']).astype(bool); s = lp < 1; o = {}
    for r, m in REG.items():
        oc = occ & m
        o[r] = [(s & m).sum() / m.sum(), (s & oc).sum() / m.sum(), (s & oc).sum() / oc.sum(), den[s & oc].sum() / den[oc].sum(), oc.sum()]
    return o
fs = sorted(glob.glob(L + 'smc_state_s15_d*.npz')); P = [shares(f) for f in fs]; M = shares(L + 'MAP.npz')
out = {}
print(f'{len(fs)} particles, tempered stage 15 (b .286); columns ALL/land | OCC/land | of occupied | of breeders | occupied cells; median (5-95 %)')
for r in REG:
    a = np.array([p[r] for p in P]); q = np.quantile(a, [.5, .05, .95], axis=0); out[r] = dict(median=q[0].tolist(), q05=q[1].tolist(), q95=q[2].tolist(), MAP=list(map(float, M[r])))
    print(f'  {r:4s} ' + ' | '.join(f'{q[0][i]:.3f} ({q[1][i]:.3f}-{q[2][i]:.3f})' for i in range(4)) + f' | {q[0][4]:.0f} ({q[1][4]:.0f}-{q[2][4]:.0f})   MAP ' + ' / '.join(f'{M[r][i]:.3f}' for i in range(4)))
json.dump(out, open('/mnt/e/Datasets/houfin/grid54/sandbox/SMC_CAND2_PROV/s15_sinks.json', 'w'), indent=1)
