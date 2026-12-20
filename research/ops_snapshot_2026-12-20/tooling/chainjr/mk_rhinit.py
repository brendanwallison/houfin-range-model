import numpy as np
src = '/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/fits/KAJR5_final/best_params.npz'
d = dict(np.load(src))
for tag, q in (('bbl', d['rh_q_bbl']), ('natal', d['rh_q_natal'])):
    e = dict(d); e['rh_q_report'] = np.asarray(float(q))
    np.savez('/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/init_p2_rhone_%s.npz' % tag, **e); print(tag, float(q))
