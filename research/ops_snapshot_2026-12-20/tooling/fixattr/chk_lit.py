import numpy as np
for a in ['04_SCR_KAJR_FINDW_F_gpu/seg2','04_SCR_KAJR_FIN_F_gpu/seg1']:
    p=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/'+a+'.npz'); print(a, float(p['log_inv_total']), float(p['n50_raw']))
