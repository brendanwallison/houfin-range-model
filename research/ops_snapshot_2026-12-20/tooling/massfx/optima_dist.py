"""optima_dist.py (user 12-09, basin check step 1, CPU only): how far apart do optima from different starts sit, in the CAND2 SMC
reference's own whitened metric (cover_read.py: u = ((x - x0) @ V) * sqrt(max(|ev|, 1)) / cal)?  Model coordinates only (the first
nc of the 438; the SMC reference x0_init must match the CAND2_F MAP's coordinates there): distance = Mahalanobis under the marginal
reference covariance of those coordinates, Sigma = V diag(cal^2 / max(|ev|,1)) V^T.  A reference draw has E|u|^2 = nc, so a typical
draw sits ~sqrt(nc) from the centre; we also report the distance along each joining line in reference SDs (1-D: d / 1)."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from draws import DrawMap

SB = '/mnt/e/Datasets/houfin/grid54/sandbox/'; z = np.load(SB + 'SMC_CAND2_REF/smc_mass.npz')
ev, V, cal, x0, x0i = z['eig_ev'], z['eig_V'], z['cal_s'], z['x0'], z['x0_init']
names = [str(s) for s in z['names']]
M = core.Model()
FITS = {k: SB + f'SCREEN/fits/{k}/best_params.npz' for k in ('CAND2_F', 'CAND2_HO', 'PNKL100_F', 'PNKL100_HOp', 'PNKL100_HOpc', 'PNKL100_HOq')}
X = {}
for k, f in FITS.items():
    try:
        dm = DrawMap(M, core.load_params(f))
        if list(dm.coords.names) != names:
            print(k, 'coordinate names differ; skipped'); continue
        X[k] = np.asarray(dm.coords.x0, np.float64); nc = X[k].size
    except Exception as e:
        print(k, 'failed:', type(e).__name__, str(e)[:200])
print('model coordinates', nc, '| CAND2_F MAP vs SMC x0_init max abs diff', float(np.max(np.abs(X['CAND2_F'] - x0i[:nc]))))
evc = np.maximum(np.abs(ev), 1.0); Sig = (V * (cal ** 2 / evc)) @ V.T; Smm = Sig[:nc, :nc]; Pmm = np.linalg.inv(Smm)
P = dict(X); P['SMC_reference_x0'] = x0[:nc]
d = lambda a, b: float(np.sqrt((P[a] - P[b]) @ Pmm @ (P[a] - P[b])))
out = {}
pairs = [('SMC_reference_x0', 'CAND2_F'), ('PNKL100_HOpc', 'PNKL100_HOq'), ('PNKL100_HOp', 'PNKL100_HOq'), ('PNKL100_HOp', 'PNKL100_HOpc'),
         ('CAND2_F', 'CAND2_HO'), ('CAND2_F', 'PNKL100_F'), ('PNKL100_F', 'PNKL100_HOpc')]
for a, b in pairs:
    if a in P and b in P:
        out[f'{a} | {b}'] = d(a, b); print(f'{a:18s} vs {b:14s}: {out[f"{a} | {b}"]:8.2f} reference SDs (typical draw from centre: {np.sqrt(nc):.1f})')
# which directions carry the separation of the independent-start twins (top coordinates by whitened contribution)
if 'PNKL100_HOpc' in P and 'PNKL100_HOq' in P:
    D = P['PNKL100_HOpc'] - P['PNKL100_HOq']; g = Pmm @ D; contrib = D * g
    top = np.argsort(-contrib)[:8]; print('twin separation, top coordinates (index, share of d^2):', [(int(i), round(float(contrib[i] / contrib.sum()), 3)) for i in top])
neg = np.argsort(ev)[:3]; print('most negative eigenvalues', ev[neg].round(2).tolist())
for j in neg[:1]:
    v = V[:, j]; w = np.abs(v[:nc]); print('neg-curvature direction: top coordinates', [(int(i), round(float(v[i]), 3)) for i in np.argsort(-w)[:8]], 'model share of |v|^2', round(float((v[:nc] ** 2).sum()), 3))
json.dump(dict(nc=nc, distances=out, neg_ev=ev[neg].tolist()), open(SB + 'SMC_CAND2_REF/optima_dist.json', 'w'), indent=1)

# ---- step 1b: have the stage-15 particles spread along the twin joining line? (pass --particles)
if '--particles' in sys.argv:
    st = np.load(SB + 'SMC_CAND2_REF/smc_state_s15.npz', allow_pickle=True)
    print('state keys', {k: st[k].shape for k in st.files if st[k].ndim})
    Xp = np.asarray(st['x'] if 'x' in st.files else st['X'], np.float64)[:, :nc]
    b = float(st['b']) if 'b' in st.files else float('nan')
    for a, c in (('PNKL100_HOpc', 'PNKL100_HOq'), ('PNKL100_HOp', 'PNKL100_HOq')):
        D = P[a] - P[c]; dd = np.sqrt(D @ Pmm @ D); e = Pmm @ D / dd          # whitened unit direction (projection in reference SDs)
        proj = (Xp - x0[:nc]) @ e
        print(f'stage-15 particles (b {b:.3f}) along {a}-{c} line: sd {proj.std():.2f}, range {proj.min():.2f} to {proj.max():.2f} reference SDs; line length {dd:.2f}; '
              f'twin positions {float((P[a] - x0[:nc]) @ e):.2f}, {float((P[c] - x0[:nc]) @ e):.2f}')
    # spread along random directions for comparison
    rng = np.random.default_rng(0); L = np.linalg.cholesky(Pmm); sds = []
    for _ in range(200):
        v = rng.standard_normal(nc); w = L @ v; w /= np.sqrt(w @ np.linalg.solve(Pmm, w)) if False else 1.
        u = L @ (v / np.linalg.norm(v)); sds.append(float(((Xp - x0[:nc]) @ u).std()))
    print('particle sd along random whitened directions: median %.2f, 95th %.2f' % (np.median(sds), np.quantile(sds, .95)))
