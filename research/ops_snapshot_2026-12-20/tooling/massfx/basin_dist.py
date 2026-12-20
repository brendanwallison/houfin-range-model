"""basin_dist.py LABEL [LABEL...]: distance of each fit's end point from the CAND2 SMC reference (and from the start displacement)."""
import os, sys, numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from draws import DrawMap
SB = '/mnt/e/Datasets/houfin/grid54/sandbox/'; z = np.load(SB + 'SMC_CAND2_REF/smc_mass.npz')
ev, V, cal, x0 = z['eig_ev'], z['eig_V'], z['cal_s'], z['x0']
M = core.Model(); evc = np.maximum(np.abs(ev), 1.); j = int(np.argmin(ev))
for lab in sys.argv[1:]:
    tag = lab.split('_')[-1]
    x = np.asarray(DrawMap(M, core.load_params(SB + f'SCREEN/fits/{lab}/best_params.npz')).coords.x0, float); nc = x.size
    Sig = (V * (cal ** 2 / evc)) @ V.T; Pmm = np.linalg.inv(Sig[:nc, :nc]); D = x - x0[:nc]
    u = (D @ V[:nc, :]) * np.sqrt(evc) / cal          # full-metric whitened coords (obs coords at reference)
    xi = np.asarray(DrawMap(M, dict(np.load(SB + f'SMC_CAND2_REF/basin_init_{tag}.npz'))).coords.x0, float)
    print(f'{lab}: Mahalanobis (model coords) {np.sqrt(D @ Pmm @ D):.2f} ref SDs; along the displaced eigenvector u_j {u[j]:+.2f} (start {((xi - x0[:nc]) @ V[:nc, j]) * np.sqrt(evc[j]) / cal[j]:+.2f}); |u| other dims {np.sqrt((u ** 2).sum() - u[j] ** 2):.2f}; max |u| {np.abs(u).max():.2f} at eig {int(np.argmax(np.abs(u)))} (ev {ev[int(np.argmax(np.abs(u)))]:.3g})')
