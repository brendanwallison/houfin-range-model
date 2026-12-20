import numpy as np
from scipy.ndimage import gaussian_filter
R = '/mnt/e/Datasets/houfin/localprod_mirror/research/field54/runs/field54_prod_v2_nib_nicom_seed1/cubes/production'
yrs = np.arange(1902, 2026)
def load(d):
    return np.stack([np.load(f'{d}/Z_latent_{y}.npy', mmap_mode='r')[..., :64] for y in yrs]).astype(np.float32)
F_ = load(f'{R}/field_d_prod_ema_s1'); E_ = load(f'{R}/desk_interp_s1_ema')
land = np.isfinite(F_).all((0, 3))
def smooth_share(dZ):          # share of the change's variance carried by spatial scales > ~2 cells (sigma 2 cells = 108 km), land-normalised
    num = 0.; den = 0.
    for k in range(dZ.shape[-1]):
        v = np.where(land, dZ[..., k], 0.); m = land.astype(float)
        sv = gaussian_filter(v, 2.); sm = gaussian_filter(m, 2.); s = np.where(sm > 1e-6, sv / np.maximum(sm, 1e-6), 0.)
        num += (s[land] ** 2).sum(); den += (v[land] ** 2).sum()
    return num / den
for nm, Z in (('prod field', F_), ('DESK EMA', E_), ('field - DESK EMA', F_ - E_)):
    sh = {y: smooth_share(Z[y - 1902] - Z[y - 1903]) for y in list(range(1990, 2026, 5)) + [2021, 2022, 2023, 2024]}
    print(nm.ljust(18), ' '.join(f'{y}:{sh[y]:.2f}' for y in sorted(sh)))
D = F_ - E_; Dl = D[:, land]
dd = np.sqrt(((Dl[1:] - Dl[:-1]) ** 2).sum(-1)).mean(1); base = dd[(yrs[1:] >= 1966) & (yrs[1:] <= 2015)]
print('|d(field - DESK EMA)| summer: base med %.4f q95 %.4f | ' % (np.median(base), np.quantile(base, .95)) + ' '.join(f'{y}:{dd[y - 1903]:.4f}' for y in range(2018, 2026)))
