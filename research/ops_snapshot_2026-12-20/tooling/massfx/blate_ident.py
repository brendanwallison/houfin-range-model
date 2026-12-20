import os, sys, numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
M = core.Model(); P = dict(core.load_params(os.environ['FF_MAP_PARAMS']))
if os.environ.get('BL_ZERO') == '1':
    P['disease_b_late'] = np.zeros_like(np.asarray(P['disease_b_late']))
R = M.run(P, audit=False); tr = R['trc']
lp = 0.; nsite = 0; has = 'disease_b_late' in tr
for k, v in tr.items():
    if v.get('type') == 'sample' and not v.get('is_observed', False):
        lp += float(np.sum(np.asarray(v['fn'].log_prob(v['value'])))); nsite += 1
na = np.asarray(R['states'][1]); out = sys.argv[1]; np.savez(out, na=na, lp=lp)
print('BL', out, 'b_late site in trace:', has, 'latent sites', nsite, 'latent log prior %.10f' % lp, 'Na sum %.12g' % na.sum())
if len(sys.argv) > 2:
    z = np.load(sys.argv[2]); print('   vs', os.path.basename(sys.argv[2]), 'max |Na diff|', float(np.abs(z['na'] - na).max()), 'log prior diff %.10f' % (lp - float(z['lp'])))
