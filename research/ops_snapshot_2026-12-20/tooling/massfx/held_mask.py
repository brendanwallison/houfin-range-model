import os, sys, numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
M = core.Model(); d = M.data
np.savez(sys.argv[1], held=np.asarray(d['obs_weight']) <= 0, orow=np.asarray(d['obs_rows']), ocol=np.asarray(d['obs_cols']), t=np.asarray(d['obs_time_indices']))
print('HELD', int((np.asarray(d['obs_weight']) <= 0).sum()), 'of', len(d['obs_weight']))
