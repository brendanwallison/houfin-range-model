"""nest_allee.py (editor 12-09, register B10 nest mismatch): size of the mated fraction A(B) inside the nest expectation at the fit.
nest expectation uses F_real = F_eff * A(census) at (nest_t, nest_ci); A at those cell-years read from the trace (nest_F_real / F_eff)."""
import os, sys, json, numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
from core import af, jnp
M = core.Model(); P = core.load_params(os.environ['FF_MAP_PARAMS']); R = M.run(P, audit=False); tr = R['trc']; x = R['x']; d = M.data
Fr = np.asarray(tr['nest_F_real']['value'], float)
t = np.asarray(d['nest_t']); ci = np.asarray(d['nest_ci']); rows, cols = np.asarray(d['nest_rows']), np.asarray(d['nest_cols'])
gam = float(np.asarray(x['allee_gamma'])); Na = np.asarray(R['states'][1])            # grid (T, Ny, Nx) or land
lr, lc = np.asarray(x['land_rows']), np.asarray(x['land_cols'])
Ag = Na if Na.ndim == 3 else None
cen = (Na[t, rows[ci], cols[ci]] if Na.ndim == 3 else None)
A = np.asarray(af.allee_mated_fraction(jnp.asarray(gam * cen)))
w = np.asarray(d['nest_w_cnt'], float) if 'nest_w_cnt' in d else np.ones_like(A)
print('nest records', A.size, '| mated fraction A at nest cell-years (census = start-of-year adults; approximate if census is post-survival):')
print('  min %.4f, 1st pct %.4f, 5th %.4f, median %.5f; share A < .99: %.3f, < .95: %.3f' % (A.min(), *np.quantile(A, [.01, .05, .5]), (A < .99).mean(), (A < .95).mean()))
print('  log-mean shift of expected fledglings if A removed: mean -log A = %.4f (records-weighted %.4f)' % (float(np.mean(-np.log(A))), float(np.sum(w * -np.log(A)) / w.sum())))
json.dump(dict(n=int(A.size), q=np.quantile(A, [0, .01, .05, .5]).tolist(), share_lt_99=float((A < .99).mean()), mean_neglogA=float(np.mean(-np.log(A)))), open('/mnt/e/Datasets/houfin/grid54/sandbox/MASSFX_CAND2/nest_allee.json', 'w'))
