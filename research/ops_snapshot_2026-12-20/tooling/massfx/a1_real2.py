"""realized leaving (A1 deterministics leave_real_*, leave_real_ratio_*) and the landing quantities X, for given param files."""
import os, sys, json, numpy as np
sys.path.insert(0, os.environ['FINALFIG_DIR'])
import core
M = core.Model(); out = {}
for lab, f in [a.split('=') for a in sys.argv[1:]]:
    R = M.run(core.load_params(f), audit=False); tr = R['trc']
    d = {k: float(np.asarray(v['value'])) for k, v in tr.items() if (('leave' in k) or k.startswith('disp_') or k.startswith('resident_share')) and np.asarray(v['value']).size == 1}
    d.update({k: float(np.asarray(v['value'])) for k, v in tr.items() if k.startswith('adult_res_rho') and np.asarray(v['value']).size == 1})
    out[lab] = d; print(lab, json.dumps({k: round(v, 4) for k, v in sorted(d.items())}), flush=True)
json.dump(out, open('/mnt/e/Datasets/houfin/grid54/sandbox/SCREEN/a1_real2.json', 'w'), indent=1)
