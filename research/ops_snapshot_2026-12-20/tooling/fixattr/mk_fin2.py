import numpy as np
R='/mnt/e/Datasets/houfin/grid54/sandbox/'
b=dict(np.load(R+'ROLL/04_SCR_KAJR_BOTH_F_gpu/seg1.npz')); b['natk_shape_z_juv']=np.float64(0.0); b['natk_shape_z_ad']=np.float64(0.0)
np.savez(R+'FIXATTR/init_fin2_KAJR.npz',**b); print(len(b))
