import numpy as np, json
z = np.load('/home/breallis/houfin/work/houfin/research/takeover_claude/inits/oor1124/specimens_oor150.npz')
print('y uniq', np.unique(z['y'])[:10], 'pos q', np.quantile(z['pos'], [0, .5, .9, 1]), 'dec', np.unique(z['dec']), 'era', np.unique(z['era']), 'cell max', z['cell'].max())
O = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2'
meta = np.load('/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache/meta.npz', allow_pickle=True); l1 = meta['l1']; lon = meta['lon']
res = {}
for e in ('1902_1950', '1966_1993'):
    b = np.load(f'{O}/band_diag_{e}.npz'); lp, occ = b['lp'], b['occ']
    y0, y1 = map(int, e.split('_')); yr = z['y'] if z['y'].max() > 1800 else None
    sel = np.ones(len(z['cell']), bool)
    if yr is not None: sel = (yr >= y0) & (yr <= y1)
    pos = (z['pos'] > 0) & sel; c = z['cell']
    pc = np.bincount(c[pos], minlength=len(lp)); nrec = np.bincount(c[sel], minlength=len(lp))
    sets = {'strict band': b['strict'], 'wide band': b['wide'], 'fails closed': b['fails'], 'viable 1.10-1.30': (lp >= 1.1) & (lp < 1.3), 'viable >= 1.10': lp >= 1.1,
            'habitat sink occupied': (lp < 1) & occ, 'habitat sink unoccupied': (lp < 1) & ~occ}
    for rn, rm in (('Great Plains', l1 == 9), ('GP west of 99W', (l1 == 9) & (lon < -99)), ('West', np.isin(l1, [6, 7, 10, 11, 12, 13])), ('All', np.ones_like(l1, bool))):
        res[f'{e}|{rn}'] = {k: (int((s & rm).sum()), int(((pc > 0) & s & rm).sum()), int(pc[s & rm].sum()), int(nrec[s & rm].sum())) for k, s in sets.items()}
        print(e, rn, 'cells, cells with positive specimen, positive specimen units, all specimen units:', res[f'{e}|{rn}'])
json.dump(res, open(f'{O}/band_diag_specimens.json', 'w'), indent=1)
