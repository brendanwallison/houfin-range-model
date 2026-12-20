import numpy as np, json
yrs = np.arange(1902, 2026)
P = {'shipped seed1': '/mnt/e/Datasets/houfin/grid54/sandbox/EARLY_ANCHOR/joint_nib_nicomjfa_seed1',
     'knot 2022 dropped': '/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/zknot_seed1'}
Z = {k: np.stack([np.load(f'{d}/Z_latent_{y}.npy', mmap_mode='r')[..., :64] for y in yrs]).astype(np.float32) for k, d in P.items()}
land = np.isfinite(Z['shipped seed1']).all((0, 3)); out = {}
for k, z in Z.items():
    zl = z[:, land]; dz = np.sqrt(((zl[1:] - zl[:-1]) ** 2).sum(-1)).mean(1); base = dz[(yrs[1:] >= 1966) & (yrs[1:] <= 2015)]
    out[k] = {str(y): float(dz[y - 1903]) for y in range(2016, 2026)} | dict(base_med=float(np.median(base)), base_q95=float(np.quantile(base, .95)))
    print(f'{k:18s} base med {np.median(base):.4f} q95 {np.quantile(base, .95):.4f} | ' + ' '.join(f'{y}:{dz[y - 1903]:.4f}' for y in range(2016, 2026)))
a, b = Z['shipped seed1'][:, land], Z['knot 2022 dropped'][:, land]
gap = np.sqrt(((a - b) ** 2).sum(-1)).mean(1)
print('mean |Z_shipped - Z_knot| by year:', ' '.join(f'{y}:{gap[y - 1902]:.4f}' for y in (1966, 1990, 2005, 2015, 2020, 2022, 2023, 2024, 2025)))
# 3-year change 2022 -> 2025 vs typical 3-year change
for k, z in Z.items():
    zl = z[:, land]; d3 = np.sqrt(((zl[3:] - zl[:-3]) ** 2).sum(-1)).mean(1); b3 = d3[(yrs[3:] >= 1966) & (yrs[3:] <= 2015)]
    print(f'{k:18s} 3-yr change to 2025 {d3[-1]:.4f} vs 1966-2015 median {np.median(b3):.4f}')
out['gap'] = {str(y): float(gap[y - 1902]) for y in range(2015, 2026)}
json.dump(out, open('/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/zknot_cmp.json', 'w'), indent=1)
