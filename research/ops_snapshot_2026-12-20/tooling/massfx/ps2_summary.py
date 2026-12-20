import numpy as np, json
z = np.load('/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/pseudo_sink_closed.npz')
mk = z['target']; ref, cE, cC = z['ref'], z['cut_export'], z['cut_closed']; g = float(z['gamma']); n50 = np.log(2.) / g
l1 = z['l1']; den = z['den']; lam25, lamE = z['lam2025'], z['lam_era']
occE = cE[-1] >= n50; occC = cC[-1] >= n50
cls = {'pseudo (persists closed)': mk & occC & occE, 'fails only when exporting': mk & occC & ~occE,
       'fails even closed': mk & ~occC, 'persists exporting but not closed': mk & occE & ~occC}
REG = {'Great Plains': l1 == 9, 'Eastern Temperate Forests': l1 == 8, 'West': np.isin(l1, [6, 7, 10, 11, 12, 13]), 'All': np.ones_like(l1, bool)}
out = {}
for r, rm in REG.items():
    W = den[mk & rm].sum(); n = (mk & rm).sum(); out[r] = {}
    for k, v in cls.items():
        s = v & rm
        out[r][k] = dict(cells=int(s.sum()), cell_share=float(s.sum() / n), breeder_share=float(den[s].sum() / W))
    print(r, {k: f"{v['cells']} cells ({v['cell_share']:.0%}), {v['breeder_share']:.0%} of breeders" for k, v in out[r].items()})
mated = lambda N: 1 - np.exp(-g * np.maximum(N, 0))
for k in ('pseudo (persists closed)', 'fails only when exporting', 'fails even closed'):
    s = cls[k]
    if s.sum() == 0: continue
    print(f'{k}: lam era median {np.median(lamE[s]):.3f}, lam 2025 median {np.median(lam25[s]):.3f}, share lam2025 < 1: {np.mean(lam25[s] < 1):.2f}; '
          f'ref 2025 density / n50 median {np.median(ref[2025 - 2010, s] / n50):.2f}; Allee deficit (1 - mated) at ref 2025 median {np.median(1 - mated(ref[2025 - 2010, s])):.3f}; '
          f'closed-run min density / n50 before end (median) {np.median(cC[:, s].max(0) / n50):.2f} max, final {np.median(cC[-1, s] / n50):.3f}')
json.dump(out, open('/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/pseudo_sink_closed_summary.json', 'w'), indent=1)
