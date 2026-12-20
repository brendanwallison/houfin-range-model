import os, sys, numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from core import af, jnp
M = core.Model(); d = M.data; SB = '/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/'
t = np.asarray(d['nest_t']); ci = np.asarray(d['nest_ci']); rows, cols = np.asarray(d['nest_rows']), np.asarray(d['nest_cols'])
out = {}
for lab in ('KA_F', 'KA_NA_F'):
    R = M.run(core.load_params(SB + lab + '/best_params.npz'), audit=False); x = R['x']; Na = np.asarray(R['states'][1])
    cen = Na[t, rows[ci], cols[ci]]; gam = float(np.asarray(x['allee_gamma'])); A = np.asarray(af.allee_mated_fraction(jnp.asarray(gam * cen)))
    lr, lc = np.asarray(x['land_rows']), np.asarray(x['land_cols']); cell = -np.ones(Na.shape[1:], int); cell[lr, lc] = np.arange(len(lr))
    k = cell[rows[ci], cols[ci]]; Fm = np.asarray(x['Fmax_flat'])[t, k]
    out[lab] = dict(A=A, cen=cen, Fm=Fm, Fmall=float(np.asarray(x['Fmax_flat']).mean()), Natot=float(Na.sum()))
low = out['KA_F']['A'] < .95
print('low-A nest records (A < .95 at KA_F):', int(low.sum()), 'of', low.size)
for lab, o in out.items():
    print(f"{lab}: low-A nests median census {np.median(o['cen'][low]):.5f}, median A {np.median(o['A'][low]):.3f}, median Fmax {np.median(o['Fm'][low]):.4f} | all nests median Fmax {np.median(o['Fm']):.4f} | mean Fmax all cell-years {o['Fmall']:.4f} | total adults {o['Natot']:.1f}")
r = lambda k: out['KA_NA_F'][k][low] / out['KA_F'][k][low]
print('ratio NA/KA at low-A nests: census median %.4f (5-95%% %.4f-%.4f); Fmax median %.4f (5-95%% %.4f-%.4f)' % (np.median(r('cen')), *np.quantile(r('cen'), [.05, .95]), np.median(r('Fm')), *np.quantile(r('Fm'), [.05, .95])))
