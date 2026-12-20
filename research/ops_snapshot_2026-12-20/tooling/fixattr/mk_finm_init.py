import numpy as np
R='/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/'
p=dict(np.load(R+'04_SCR_KAJR_FINSD01_F_gpu/seg1.npz')); m=np.load(R+'04_SCR_KAJR_MIX_F_gpu/seg1.npz')
p['intro_mix_end_z']=np.asarray(m['intro_mix_end_z'])
np.savez('/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/init_finmdw01.npz',**p); print('end_z',float(p['intro_mix_end_z']),'sigma',float(p['laplace_route_sigma']))
