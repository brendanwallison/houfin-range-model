"""herr/mk_mean_init_dwns.py (12-19, = vifin/mk_mean_init_fp.py for the leader FINDWNS05): SMC start params at the flow mean + matching reference file (no x0_init; pws10 REF_MODE off).
Model coords x[:nc] -> sites by DrawMap.to_params (verified exact on this model); nuisance tail -> laplace_* blocks
(order bbl 12, cbc_counts 5 with [3] fixed, natal 2 fixed, specimens 4; fixed values from the FP init).
Check: a DrawMap rebuilt AT the new params must return coords.x0 == mean[:nc]."""
import json, sys, os, numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR']); import core
sys.path.insert(0, '/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/herr/dm'); import draws as DR
V = '/mnt/e/Datasets/houfin/grid54/sandbox/VI_DWNS/'
fm = np.load(V + 'DWNS_flowmom_mean.npz', allow_pickle=True); mu = fm['x0']; ref = np.load(V + 'DWNS_mass.npz', allow_pickle=True)
M = core.Model(); MAP = core.load_params(core.MAP_PARAMS); dm = DR.DrawMap(M, MAP); nc = dm.nc
print('nc', nc, 'n', mu.size, 'verify', dm.verify(V + 'DWNS_mass.npz'))
P = dm.to_params(mu)
bp = dict(np.load(core.MAP_PARAMS))
for k in dm.coords.names: bp[k] = np.asarray(P[k])
t = mu[nc:]; assert t.size == 415 - nc == 20, t.size
bp['laplace_bbl'] = t[0:12]
cc = np.array(bp['laplace_cbc_counts'], np.float64); cc[[0, 1, 2, 4]] = t[12:16]; bp['laplace_cbc_counts'] = cc   # [3] fixed (SMC_FIX_TAIL)
bp['laplace_specimens'] = t[16:20]                                                                                      # natal 2 fixed
out = V + 'DWNS_flowmean_init.npz'; np.savez(out, **bp)
dm2 = DR.DrawMap(M, core.load_params(out)); x0n = np.asarray(dm2.coords.x0)
print('model-coord round trip max |x0(new params) - mu|:', float(np.abs(x0n - mu[:nc]).max()))
print('cbc_counts full', np.round(cc, 4), 'locked', np.round(np.load(core.MAP_PARAMS)['laplace_cbc_counts'], 4))
z = {k: fm[k] for k in ('H', 'x0', 'names', 'eig_V', 'eig_ev', 'cal_s')}
np.savez_compressed(V + 'DWNS_smcref_flowmean.npz', **z, note='12-19 leader FINDWNS05 SMC reference: Gaussian, cov of dwns flow2 s1+s2 draws (2000), centred at flow mean; REF_MODE off; use SMC_FLOOR=1e-6; init = DWNS_flowmean_init.npz')
print('wrote', out, 'and DWNS_smcref_flowmean.npz', sorted(z))
