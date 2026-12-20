import os, sys, numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
M = core.Model(); P = core.load_params(os.environ['FF_MAP_PARAMS']); R = M.run(P, audit=False); tr = R['trc']
v = np.asarray(tr['nest_F_real']['value'], float); na = np.asarray(R['states'][1])
out = sys.argv[1]; np.savez(out, nest=v, na=na)
print('NEST', out, 'nest_F_real sum %.12g min %.6g' % (v.sum(), v.min()), 'Na sum %.12g' % na.sum())
if len(sys.argv) > 2:
    z = np.load(sys.argv[2]); print('vs', sys.argv[2], 'max |nest diff|', float(np.abs(z['nest'] - v).max()), 'max |Na diff|', float(np.abs(z['na'] - na).max()), 'nest ratio min/median', float((v / z['nest']).min()), float(np.median(v / z['nest'])))
