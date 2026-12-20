import numpy as np, json
yrs = np.arange(1902, 2026); E = '/mnt/e/Datasets/houfin/grid54/sandbox/EARLY_ANCHOR'; out = {}
for s in (1, 2):
    P = {'shipped': f'{E}/joint_nib_nicomjfa_seed{s}', 'anchored': f'{E}/joint_nib_nicomjfa_ka_seed{s}'}
    Z = {k: np.stack([np.load(f'{d}/Z_latent_{y}.npy', mmap_mode='r') for y in yrs]).astype(np.float32) for k, d in P.items()}
    land = np.isfinite(Z['shipped']).all((0, 3))
    for k, z in Z.items():
        for blk, sl in (('summer', slice(0, 64)), ('winter', slice(64, 128))):
            zl = z[:, land, sl]; dz = np.sqrt(((zl[1:] - zl[:-1]) ** 2).sum(-1)).mean(1); b = dz[(yrs[1:] >= 1966) & (yrs[1:] <= 2015)]
            out[f's{s}|{k}|{blk}'] = dict(med=float(np.median(b)), q95=float(np.quantile(b, .95)), y2023=float(dz[-3]), y2024=float(dz[-2]), y2025=float(dz[-1]))
            print(f'seed{s} {k:8s} {blk}: 1966-2015 med {np.median(b):.4f} q95 {np.quantile(b, .95):.4f} | 2023 {dz[-3]:.4f} 2024 {dz[-2]:.4f} 2025 {dz[-1]:.4f}')
    a, b_ = Z['shipped'][:, land], Z['anchored'][:, land]; gap = np.sqrt(((a - b_) ** 2).sum(-1)).mean(1)
    pre = gap[(yrs >= 1966) & (yrs <= 2023)]; early = gap[yrs < 1966]
    out[f's{s}|gap'] = dict(mean_1966_2023=float(pre.mean()), max_1966_2023=float(pre.max()), mean_pre1966=float(early.mean()), max_pre1966=float(early.max()), y2025=float(gap[-1]))
    print(f'seed{s} |shipped-anchored|: 1966-2023 mean {pre.mean():.4f} max {pre.max():.4f}; pre-1966 mean {early.mean():.4f} max {early.max():.4f}; 2025 {gap[-1]:.4f}')
json.dump(out, open('/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/ka_check.json', 'w'), indent=1)
