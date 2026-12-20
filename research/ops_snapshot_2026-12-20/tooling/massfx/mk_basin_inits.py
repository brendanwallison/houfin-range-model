"""mk_basin_inits.py (user 12-09, basin check step 2): CAND2_F MAP displaced +-K reference SDs along the SMC reference's
negative-curvature eigenvector (in sampler coordinates: x = x0 + K V_j / s_j, s = sqrt(max(|ev|,1)) / cal), mapped to a full
best_params-style npz with the fit's own DrawMap (model coordinates only; every other site keeps the MAP value).
Checks: the K = 0 map reproduces the MAP params exactly; reports the objective-free displacement in key parameters."""
import os, sys
import numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from draws import DrawMap

SB = '/mnt/e/Datasets/houfin/grid54/sandbox/'; z = np.load(SB + 'SMC_CAND2_REF/smc_mass.npz')
ev, V, cal, x0 = z['eig_ev'], z['eig_V'], z['cal_s'], z['x0']
M = core.Model(); MAP = core.load_params(SB + 'SCREEN/fits/CAND2_F/best_params.npz'); dm = DrawMap(M, MAP); nc = dm.nc
j = int(np.argmin(ev)); s = np.sqrt(max(abs(ev[j]), 1.)) / cal[j]; v = V[:, j]
print('eigenvalue', ev[j], 'model share', float((v[:nc] ** 2).sum()))
c0 = dm.coords.constrain(np.asarray(dm.coords.x0, np.float64))
print('K=0 max abs site error vs MAP', max(float(np.max(np.abs(np.asarray(c0[k], float) - np.asarray(MAP[k], float)))) for k in dm.coords.names))
print('reference x0 vs MAP coordinates max abs', float(np.max(np.abs(x0[:nc] - np.asarray(dm.coords.x0)))))
for K in (+4.0, -4.0):
    x = np.asarray(dm.coords.x0, np.float64) + K * v[:nc] / s
    xf = np.zeros(435); xf[:nc] = x   # to_params only reads [:nc]
    P = dict(MAP); P.update({k: np.asarray(dm.coords.constrain(np.asarray(x))[k]) for k in dm.coords.names})
    tag = 'p4' if K > 0 else 'm4'
    np.savez(SB + f'SMC_CAND2_REF/basin_init_{tag}.npz', **{k: np.asarray(v_) for k, v_ in P.items()})
    ch = sorted(((float(np.max(np.abs(np.asarray(P[k], float) - np.asarray(MAP[k], float)))), k) for k in dm.coords.names), reverse=True)[:6]
    print(tag, 'largest site changes', [(k, round(d, 4)) for d, k in ch])
