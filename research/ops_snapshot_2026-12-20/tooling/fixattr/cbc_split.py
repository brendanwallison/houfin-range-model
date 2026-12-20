# cbc_split.py TAG : early-CBC cost tangents by region x decade (positive = this data wants the coordinate LOWER)
import sys, numpy as np
TAG = sys.argv[1]; E = '/mnt/e/Datasets/houfin/grid54/sandbox/'
R = np.load(E + f'FIXATTR/cbcrows_{TAG}.npz'); C = np.load('/work/07980/bwa386/ls6/houfin/research/takeover_claude/inits/oor1124/cbc_early_oor150.npz')
m = np.load(E + 'FINALFIG_FP/cache/meta.npz', allow_pickle=True); yrs = m['years'].astype(int)
loc = C['cbc_source_idx'][np.arange(len(C['cbc_source_idx'])), np.argmax(C['cbc_w_local'], 1)]
circ, t = C['cbc_circle'], C['cbc_t']; assert len(circ) == len(R['ll0'])
cell = loc[circ]; l1 = m['l1'][cell]; lon = m['lon'][cell]; yr = yrs[t]
reg = np.where(l1 == 9, 'Great Plains', np.where(l1 == 8, 'E Temperate Forests', np.where(np.isin(l1, [5]), 'Northern Forests', 'West')))
names = [k[3:] for k in R.files if k.startswith('ll_')]
print('rows', len(t), 'years', yr.min(), yr.max())
for n in names:
    tan = -R[f'll_{n}']
    print(f'\n### {n}: early-CBC tangent total {R[f"cc_{n}"]:+.0f}, rows sum {tan.sum():+.0f}')
    dec = [(1900, 1939), (1940, 1949), (1950, 1959), (1960, 1965)]
    print('| region | ' + ' | '.join(f'{a}-{b}' for a, b in dec) + ' | all |'); print('|---' * (len(dec) + 2) + '|')
    for g in ('West', 'Great Plains', 'E Temperate Forests', 'Northern Forests'):
        k = reg == g
        print(f'| {g} | ' + ' | '.join(f'{tan[k & (yr >= a) & (yr <= b)].sum():+.0f}' for a, b in dec) + f' | {tan[k].sum():+.0f} |')
    k = reg == 'Great Plains'
    print('Great Plains by longitude: ' + ', '.join(f'{-lo}-{-lo-3}W {tan[k & (lon >= lo) & (lon < lo + 3)].sum():+.0f}' for lo in range(-106, -94, 3)))
    i = np.argsort(-np.abs(tan))[:8]
    print('top rows: ' + '; '.join(f'{reg[j]} {lon[j]:.0f}W {yr[j]} y={C['cbc_count'][j]:.0f} {tan[j]:+.0f}' for j in i))
