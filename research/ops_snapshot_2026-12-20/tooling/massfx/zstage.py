import numpy as np, json
R = '/mnt/e/Datasets/houfin/localprod_mirror/research/field54/runs/field54_prod_v2_nib_nicom_seed1/cubes/production'
J = '/mnt/e/Datasets/houfin/grid54/sandbox/EARLY_ANCHOR'
ST = [('DESK raw', f'{R}/desk_interp_s1'), ('DESK EMA', f'{R}/desk_interp_s1_ema'), ('prod field', f'{R}/field_d_prod_ema_s1'),
      ('joint seed1', f'{J}/joint_nib_nicomjfa_seed1'), ('joint ens2', f'{J}/joint_nib_nicomjfa_ens2')]
yrs = np.arange(1902, 2026)
out = {}
for nm, d in ST:
    Z = np.stack([np.load(f'{d}/Z_latent_{y}.npy', mmap_mode='r') for y in yrs]).astype(np.float32)   # (T, H, W, 128)
    land = np.isfinite(Z).all((0, 3))
    Zl = Z[:, land]                                                                                   # (T, N, 128)
    res = {}
    for blk, sl in (('summer', slice(0, 64)), ('winter', slice(64, 128))):
        dZ = np.sqrt(((Zl[1:, :, sl] - Zl[:-1, :, sl]) ** 2).sum(-1)).mean(1)                       # per year t (vs t-1)
        base = dZ[(yrs[1:] >= 1966) & (yrs[1:] <= 2015)]
        res[blk] = dict(med=float(np.median(base)), q95=float(np.quantile(base, .95)), **{str(y): float(dZ[y - 1903]) for y in range(2018, 2026)})
    out[nm] = res
    s = res['summer']; w = res['winter']
    print(f"{nm:12s} summer: base med {s['med']:.4f} q95 {s['q95']:.4f} | " + ' '.join(f"{y}:{s[str(y)]:.4f}" for y in range(2020, 2026)))
    print(f"{'':12s} winter: base med {w['med']:.4f} q95 {w['q95']:.4f} | " + ' '.join(f"{y}:{w[str(y)]:.4f}" for y in range(2020, 2026)))
json.dump(out, open('/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/zstage.json', 'w'), indent=1)
