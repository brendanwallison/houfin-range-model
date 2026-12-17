"""Task 1a (regk, 2026-11-11): model-implied adult breeding dispersal at a fitted mode vs BBL.

At the mode (best_params.npz, overlay via AGE_MODEL_CONFIG): adult departure p_a(t, c) = Veit min(A_{t-1}/K_t, 1) (smoothed as
age_forward, k = 10) x (1 - nu w_nat); annual share of breeding adults leaving their 54-km cell = p_a (1 - k0_A), k0_A = the
adult kernel's own-cell mass (land-normalised per origin: own-cell / edge correction). Breeder-weighted (A_{t-1}) by CEC L1
region (West = 6,7,10,11,12,13; Great Plains 9; Eastern Temperate Forests 8) and also by banding-longitude bands, by era.
Implied adult distance distribution among cell leavers: the adult kernel's off-own-cell mass by cell-centre distance
(origin-averaged over land with the breeder weights of the region). Writes OUT/adult_model.json.
Usage: local_takeover_run.sh regk_adult_model.py PARAMS OUT_JSON
"""
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(os.environ['TAKEOVER_CODE_ROOT']) / 'research' / 'exp'))
import jax.numpy as jnp
from numpyro import handlers
from harness import Sandbox, ap

P_, OUTJ = sys.argv[1], sys.argv[2]
sb = Sandbox(os.environ['SBX_REFINED'])
lat = {k: jnp.asarray(v) for k, v in sb.lat.items()}
with np.load(P_) as z:
    lat.update({k: jnp.asarray(z[k]) for k in z.files if not k.startswith('laplace_')})
tr = handlers.trace(handlers.seed(handlers.substitute(ap.build_model_2d, data=lat), 104)).get_trace(data=sb.data, prior_scale=1.)
yrs = np.asarray(sb.years).astype(int); T = len(yrs); rows, cols = np.asarray(sb.rows), np.asarray(sb.cols); N = len(rows)
Nx = np.asarray(sb.data['land_mask']).shape[1]
v = lambda n: np.asarray(tr[n]['value'])
Na = v('Na_grid')[:, rows, cols]                       # (T, N) adults after dispersal (breeders)
K = v('K_flat').reshape(T, -1); K = K if K.shape[1] == N else K[:, rows * Nx + cols]
nu = float(v('native_departure_r')) if 'native_departure_r' in tr else 0.0
ip = np.asarray(sb.data['initpop_latent'])[rows, cols]; w_nat = ip / max(ip.max(), 1e-12)
x = Na[:-1] / np.maximum(K[1:], 1e-6)
sp = np.log1p(np.exp(10.0 * (x - 1.0))) / 10.0
p = np.clip(x - sp, 1e-6, 1.0) * (1.0 - nu * w_nat)[None]       # (T-1, N) departure in step t = 1..T-1
wgt = Na[:-1]
# adult kernel own-cell share per origin, land-normalised: k(0) / edge(c)
fk = np.real(np.fft.ifft2(np.asarray(sb.data['adult_fft_kernel']))).astype(np.float64)
ec = np.asarray(sb.data['adult_edge_correction'])[rows, cols].astype(np.float64)
k0 = fk[0, 0] / np.maximum(ec, 1e-6)
leave = p * (1.0 - k0)[None]
Ly, Lx = fk.shape
xx = np.where(np.arange(Lx) <= Lx // 2, np.arange(Lx), np.arange(Lx) - Lx); yy = np.where(np.arange(Ly) <= Ly // 2, np.arange(Ly), np.arange(Ly) - Ly)
rk = np.sqrt(yy[:, None] ** 2 + xx[None, :] ** 2) * 54.0
mv = rk > 0; kk = fk / fk.sum()
o = np.argsort(rk[mv]); dsort = rk[mv][o]; csum = np.cumsum(kk[mv][o]) / kk[mv].sum()
kq = lambda q: float(dsort[np.searchsorted(csum, q)])
kernel = dict(own_cell_raw=float(kk[0, 0]), own_cell_land_median=float(np.median(k0)), leaver_mean_km=float((kk[mv] * rk[mv]).sum() / kk[mv].sum()),
              leaver_median_km=kq(.5), leaver_q90_km=kq(.9), leaver_gt155=float(kk[mv & (rk > 155.36)].sum() / kk[mv].sum()),
              leaver_gt483=float(kk[mv & (rk > 482.74)].sum() / kk[mv].sum()),
              note='cell-centre distances; continuous-kernel quantities in ADULT_KERNEL_VL.json')
eco = np.asarray(sb.eco_code); lon = np.asarray(sb.lon)
REG = {'West (CEC 6,7,10-13)': np.isin(eco, (6, 7, 10, 11, 12, 13)), 'Great Plains (CEC 9)': eco == 9, 'ETF (CEC 8)': eco == 8,
       'lon < 100 W': lon < -100, 'lon 100-95 W': (lon >= -100) & (lon < -95), 'lon >= 95 W': lon >= -95, 'lon >= 80 W': lon >= -80}
ERAS = ((1903, 1950), (1951, 1965), (1966, 1993), (1994, 2009), (2010, 2025))
out = dict(params=P_, nu=nu, kernel=kernel, rows={})
ty = yrs[1:]
for rn, m in REG.items():
    for lo, hi in ERAS:
        e = (ty >= lo) & (ty <= hi)
        W_ = wgt[e][:, m]; s = W_.sum()
        if s <= 0:
            continue
        out['rows'][f'{rn} | {lo}-{hi}'] = dict(
            breeders=float(s / e.sum()), p_depart=float((p[e][:, m] * W_).sum() / s), leave_cell=float((leave[e][:, m] * W_).sum() / s),
            stay_cell=float(1 - (leave[e][:, m] * W_).sum() / s), xA_over_K=float((np.minimum(x[e][:, m], 2) * W_).sum() / s),
            native_scale=float(((1 - nu * w_nat)[m][None] * W_).sum() / s))
json.dump(out, open(OUTJ, 'w'), indent=1)
print(json.dumps(kernel))
for k_, r in out['rows'].items():
    print(f'{k_}: breeder-weighted p_depart {r["p_depart"]:.3f}, leave cell {r["leave_cell"]:.3f} (stay {r["stay_cell"]:.3f}), '
          f'A/K {r["xA_over_K"]:.3f}, native scale {r["native_scale"]:.3f}')
