import os, sys, numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
M = core.Model(); d = M.data
for k in sorted(d.keys()):
    v = d[k]
    try: a = np.asarray(v); print(k, a.dtype, a.shape)
    except Exception: print(k, type(v))
P = core.load_params(core.MAP_PARAMS); R = M.run(P, audit=False); x = R['x']
print('XKEYS', sorted(k for k in x.keys() if 'K' in k or 'cap' in k.lower()))
print('lam', np.asarray(R['lam']).shape)
