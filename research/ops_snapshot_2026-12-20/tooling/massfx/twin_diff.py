import os, sys, numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from draws import DrawMap
SB = '/mnt/e/Datasets/houfin/grid54/sandbox/'; z = np.load(SB + 'SMC_CAND2_REF/smc_mass.npz')
ev, V, cal = z['eig_ev'], z['eig_V'], z['cal_s']
M = core.Model(); A = core.load_params(SB + 'SCREEN/fits/PNKL100_HOpc/best_params.npz'); B = core.load_params(SB + 'SCREEN/fits/PNKL100_HOq/best_params.npz')
dA = DrawMap(M, A); dB = DrawMap(M, B); xa, xb = np.asarray(dA.coords.x0, float), np.asarray(dB.coords.x0, float); nc = xa.size
evc = np.maximum(np.abs(ev), 1.); Sig = (V * (cal ** 2 / evc)) @ V.T; sd = np.sqrt(np.diag(Sig)[:nc]); Pmm = np.linalg.inv(Sig[:nc, :nc])
D = xa - xb; g = Pmm @ D; c = D * g
# coordinate -> site name via sizes in the coordinate order
names = list(dA.coords.names); sizes = [int(np.asarray(A[n]).size) for n in names]
lab = [f'{n}[{i}]' for n, s in zip(names, sizes) for i in range(s)]
print('sizes sum', sum(sizes), 'nc', nc)
print('d^2', float(D @ g), '| raw coordinate differences: max', float(np.abs(D).max()), 'median', float(np.median(np.abs(D))))
print('largest |difference| in sampler coordinates (value, in reference marginal SDs):')
for i in np.argsort(-np.abs(D))[:10]:
    print(f'  {lab[i] if i < len(lab) else i:38s} diff {D[i]:+.4f}  marginal ref sd {sd[i]:.4f}  ({D[i] / sd[i]:+.1f} sd)  share of d^2 {c[i] / c.sum():+.2f}')
print('largest shares of d^2:')
for i in np.argsort(-c)[:6]:
    print(f'  {lab[i] if i < len(lab) else i:38s} diff {D[i]:+.4f}  marginal sd {sd[i]:.4f}  share {c[i] / c.sum():+.2f}')
print('marginal ref sd: median %.4f; 10th %.5f; 90th %.4f' % tuple(np.quantile(sd, [.5, .1, .9])))
