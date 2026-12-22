"""herr/mk_mean_init_4fn.py (12-21, = mk_mean_init_dwns.py for the simplified four-field leader 4FNC_F): SMC start params at the
flow mean + matching reference file. usage: mk_mean_init_4fn.py FLOWMOM_IN TAG   (TAG names outputs 4FN_smcref_<TAG>.npz / 4FN_<TAG>_init.npz)
Model coords x[:nc] -> sites by DrawMap.to_params; nuisance tail -> laplace_* blocks (bbl 12, cbc_counts 5 with [3] fixed, natal 2 fixed, specimens 4).
Checks: DrawMap.verify against 4FN_mass.npz (names + x0_init -> MAP), and a DrawMap rebuilt AT the new params returns coords.x0 == mean[:nc]."""
import sys, os, numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR']); import core
sys.path.insert(0, '/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/herr/dm'); import draws as DR
V = '/mnt/e/Datasets/houfin/grid54/sandbox/VI_4FN/'
fin, tag = sys.argv[1], sys.argv[2]
fm = np.load(V + fin, allow_pickle=True); mu = fm['x0']
M = core.Model(); MAP = core.load_params(core.MAP_PARAMS); dm = DR.DrawMap(M, MAP); nc = dm.nc
print('nc', nc, 'n', mu.size, 'verify', dm.verify(V + '4FN_mass.npz'))
P = dm.to_params(mu)
bp = dict(np.load(core.MAP_PARAMS))
for k in dm.coords.names: bp[k] = np.asarray(P[k])
t = mu[nc:]; assert t.size == 415 - nc == 20, t.size
bp['laplace_bbl'] = t[0:12]
cc = np.array(bp['laplace_cbc_counts'], np.float64); cc[[0, 1, 2, 4]] = t[12:16]; bp['laplace_cbc_counts'] = cc
bp['laplace_specimens'] = t[16:20]
out = V + f'4FN_{tag}_init.npz'; np.savez(out, **bp)
dm2 = DR.DrawMap(M, core.load_params(out)); x0n = np.asarray(dm2.coords.x0)
print('model-coord round trip max |x0(new params) - mu|:', float(np.abs(x0n - mu[:nc]).max()))
z = {k: fm[k] for k in ('H', 'x0', 'names', 'eig_V', 'eig_ev', 'cal_s')}
np.savez_compressed(V + f'4FN_smcref_{tag}.npz', **z, note=f'12-21 leader 4FNC_F SMC reference from {fin}: Gaussian centred at its mean; REF_MODE off; SMC_FLOOR=1e-6; init = 4FN_{tag}_init.npz')
print('wrote', out, f'and 4FN_smcref_{tag}.npz')
