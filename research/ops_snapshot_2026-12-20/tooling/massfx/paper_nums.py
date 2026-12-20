import numpy as np, json
C = '/mnt/e/Datasets/houfin/grid54/sandbox/FINALFIG_CAND2/cache/'; MX = '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/'
meta = np.load(C + 'meta.npz', allow_pickle=True); l1 = meta['l1']; GP = l1 == 9
for tag, f in (('new', 'MAP.npz'), ('old', 'old_1e4occ_MAP.npz')):
    z = np.load(C + f, allow_pickle=True)
    for e in ('1902_1950', '2010_2025'):
        lp, Cc, den, oc = z[f'lampot_{e}'], np.nan_to_num(z[f'C_{e}'], nan=-1), z[f'den_{e}'], z[f'occ_{e}'].astype(bool)
        ps = oc & (lp >= 1) & (Cc < 1)
        print(f"{tag} {e}: all occupied {oc.sum()} | sinks of occupied {((lp < 1) & oc).sum() / oc.sum():.3f} | viable C<1 of occupied {ps.sum() / oc.sum():.3f}, of breeders {den[ps].sum() / den[oc].sum():.3f} | GP occupied/land {(oc & GP).sum() / GP.sum():.3f}, GP sinks of occupied {((lp < 1) & oc & GP).sum() / (oc & GP).sum():.3f}")
for fn in ('tail_closedbase.json', 'tail_t2.json'):
    t = json.load(open(MX + fn))
    def walk(o, p=''):
        if isinstance(o, dict):
            for k, v in o.items(): walk(v, p + '/' + str(k))
        elif isinstance(o, (int, float)) and 'true sink' in p and ('/kept' in p or '/cells' in p) and 'n50' in p and ('GP' in p or 'All' in p) and '2025' in p and 'share' not in p and 'land' not in p:
            print(fn, p, o)
    walk(t)
