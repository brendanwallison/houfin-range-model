"""Absolute-abundance bridge (user, 2026-11-08; rebuilt 2026-11-10 for the breeder census, audit A3-1 / A3-4):
calibrate the model to birds/km2 with the Partners in Flight continental total (~40 M House Finches, US + Canada; 20 M low),
then express the founder pin, the K floor, the Allee half-point and K / density in birds.

Basis (2026-11-10). The BBS count reads the June BREEDERS of year t: expected count on a typical (median) route =
pop_scalar x Na[t] x e^(eta FY); on the MEAN route x e^(sigma^2/2). So one model unit of breeders = q = pop_scalar x
e^(sigma^2/2) mean-route counts, exactly (checked against expected_obs_before_observer below). PIF totals are breeding-season
birds, so the bridge scales BREEDERS: X = PIF / sum_c [q Na_c(2010-19) x LAND km2_c] birds/km2 per mean-route count, US + CA
cells. LAND area = land_fraction_54km.npy x 2,916 km2 (birds live on land; the whole-cell area overstated coastal cells).
Before 2026-11-10 the bridge scaled the post-breeding total N_t (whole-cell area) while the count read N_(t-1).
Usage (via research/bin/local_takeover_run.sh, AGE_MODEL_CONFIG = the fit's overlay): python abs_calib.py RUN/best_params.npz
"""
import os, sys, math, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(os.environ['TAKEOVER_CODE_ROOT']) / 'research' / 'exp'))
import jax.numpy as jnp
from numpyro import handlers
from harness import Sandbox, ap
from src.config_utils import load_age_model_config
LAND_FRACTION = os.environ.get('LAND_FRACTION', '/mnt/e/Datasets/houfin/grid54/land_mask/land_fraction_54km.npy')
sb = Sandbox(os.environ['SBX_REFINED'])
lat, lon = np.asarray(sb.latd), np.asarray(sb.lon); rows, cols = np.asarray(sb.rows), np.asarray(sb.cols)
B = np.array([(-118., 32.5), (-117.1, 32.5), (-114.7, 32.7), (-111.0, 31.3), (-108.2, 31.3), (-108.2, 31.8), (-106.5, 31.8), (-104.5, 29.6),
              (-103.0, 29.0), (-101.4, 29.8), (-99.5, 27.5), (-97.2, 25.9)])
mex = (lat < np.interp(lon, B[:, 0], B[:, 1])) & (lon < -97.)
us = ~mex
z = np.load(sys.argv[1]); lt = {k: jnp.asarray(v) for k, v in sb.lat.items()}; lt.update({k: jnp.asarray(z[k]) for k in z.files if not k.startswith('laplace_')})
sig = float(z['laplace_route_sigma'])
tr = handlers.trace(handlers.seed(handlers.substitute(ap.build_model_2d, data=lt), 1)).get_trace(data=sb.data, prior_scale=1.)
yrs = np.asarray(sb.years).astype(int); T = len(yrs)
pop = float(np.asarray(sb.data['pop_scalar']))
Na = np.asarray(tr['Na_grid']['value']); Nj = np.asarray(tr['Nj_grid']['value'])
brd = Na[:, rows, cols]                                          # breeders (BBS-scale quantity), (T, land)
# check: the model's expected count (before the observer effect) is pop_scalar x Na[t] at the row's cell-year
ti = np.asarray(sb.data['obs_time_indices']); orow, ocol = np.asarray(sb.data['obs_rows']), np.asarray(sb.data['obs_cols'])
mu0 = np.asarray(tr['expected_obs_before_observer']['value']); a_row = Na[ti, orow, ocol]
ok = (np.asarray(sb.data['obs_obsroute_idx']) >= 0) & (a_row > 1e-6)
ratio = mu0[ok] / a_row[ok]
print(f'check expected_obs_before_observer / Na[t]: median {np.median(ratio):.6f}, min {ratio.min():.6f}, max {ratio.max():.6f} (pop_scalar {pop})')
q = pop * math.exp(.5 * sig ** 2)                                # mean-route counts per model unit of breeders
lf = np.load(LAND_FRACTION)[rows, cols].astype(float)
A_land = sb.cell_km2 * lf                                        # km2 of land per cell
w = (yrs >= 2010) & (yrs <= 2019)
rc = brd[w].mean(0) * q                                          # mean-route count of breeders per cell, 2010-19
S = float((rc[us] * A_land[us]).sum())
S_full = float((rc[us] * sb.cell_km2).sum())
print(f'q = pop_scalar e^(sigma^2/2) = {pop} x {math.exp(.5 * sig ** 2):.4f} = {q:.3f} mean-route counts per model unit (sigma {sig:.4f})')
print(f'US+CA cells {int(us.sum())} | land km2 {A_land[us].sum():.4g} (whole-cell {sb.cell_km2 * us.sum():.4g}) | sum rc x land km2 {S:.4e} (whole-cell {S_full:.4e})')
cfg = load_age_model_config()['population_model']
floor = float(cfg.get('capacity_floor_internal', 0.)); n50_rc = float(np.logaddexp(0., cfg['pinned_sites']['n50_raw']))
g = float(np.asarray(tr['allee_gamma']['value'])); kA = getattr(ap, 'ALLEE_AGG_K', None)
pc = 1. if getattr(__import__('src.model.age_forward', fromlist=['x']), 'ALLEE_PER_CAPITA', False) else 0.
x_half = math.log(2.) if kA is None else kA * (2. ** (1. / (kA + pc)) - 1.)
half_int = x_half / g                                            # model units of breeders at mated fraction .5
K = np.asarray(tr['K_flat']['value']).reshape(T, -1); K = K if K.shape[1] == len(rows) else K[:, rows * sb.Nx + cols]
occ = brd[w].mean(0) > .01 * np.median(K[w].mean(0))
inv = np.asarray(sb.data['inv_locations'])[:int(np.asarray(tr['inv_pop_relative']['value']).shape[0])]
it = int(np.asarray(sb.data['inv_timestep'])); inv_pop = np.asarray(tr['inv_pop_relative']['value'])
lfg = np.zeros((int(rows.max()) + 1, int(cols.max()) + 1)); lfg[rows, cols] = A_land
for Ntot in (40e6, 20e6):
    X = Ntot / S                                                 # birds / km2 per mean-route count
    per_unit = q * X                                             # birds / km2 per model unit (breeders)
    print(f'--- PIF {Ntot / 1e6:.0f} M: 1 mean-route count = {X:.3f} birds/km2 | 1 typical-route count = {X * math.exp(.5 * sig ** 2):.3f} | '
          f'1 model unit = {per_unit:.2f} birds/km2')
    print(f'  floor {floor:.6f} internal = {floor * pop:.4f} typical-route counts = {floor * per_unit:.3f} birds/km2')
    print(f'  Allee half-point (mated .5) {half_int:.6f} internal = {half_int * pop:.5f} typical-route counts = {half_int * per_unit:.4f} birds/km2 '
          f'(n50 pin {n50_rc:.4f} RC = {n50_rc / pop * per_unit:.4f} birds/km2)')
    for nm, val in (('median K, occupied US+CA cells 2010-19', np.median(K[w].mean(0)[occ & us])),
                    ('median breeder density, occupied US+CA 2010-19', np.median(brd[w].mean(0)[occ & us]))):
        print(f'  {nm}: {val:.4f} model units = {val * per_unit:.3f} birds/km2')
    for (r, c), pulse in zip(inv, inv_pop.sum(1)):
        print(f'  founders {pulse:.6f} internal at cell ({r},{c}) land {lfg[r, c]:.0f} km2 ({lfg[r, c] / sb.cell_km2:.3f} of the cell) -> '
              f'{pulse * per_unit * lfg[r, c]:.0f} birds (whole-cell area: {pulse * per_unit * sb.cell_km2:.0f})')
    for dt in (0, 1, 2):
        t = it + dt
        s_b = float(sum(Na[t, r, c] for r, c in inv)); s_t = float(sum(Na[t, r, c] + Nj[t, r, c] for r, c in inv))
        print(f'  release cell(s) {yrs[t]}: breeders {s_b:.5f} ({sum(Na[t, r, c] * per_unit * lfg[r, c] for r, c in inv):.0f} birds), '
              f'post-breeding total {s_t:.5f} ({sum((Na[t, r, c] + Nj[t, r, c]) * per_unit * lfg[r, c] for r, c in inv):.0f} birds)')
