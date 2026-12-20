import numpy as np
R='/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/'
a=set(np.load(R+'04_SCR_KAJR_MIX_F_gpu/seg1.npz').files); b=set(np.load(R+'04_SCR_KAJR_FIN_F_gpu/seg1.npz').files)
m=np.load(R+'04_SCR_KAJR_MIX_F_gpu/seg1.npz')
print('MIX only:', {k: np.round(m[k],3).tolist() for k in a-b}); print('FIN only:', sorted(b-a))
