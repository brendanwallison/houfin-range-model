import numpy as np, glob
D='/mnt/e/Datasets/houfin/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_nib_nicomjfa'
L=lambda s: np.memmap(glob.glob(D+s+'/Z_gathered_*.dat')[0],dtype=np.float32,mode='r').reshape(124,4318,64)
E,A,B,E2=L('_ens2fp'),L('_seed1_rfpers'),L('_seed2_rfpers'),L('_ens2_rfpers')
M=(np.asarray(A,np.float64)+B)/2
for nm,X in [('ens2fp',E),('ens2_rfpers',E2)]:
    X=np.asarray(X,np.float64); print(nm,'vs seed mean: max abs',np.abs(X-M).max(),' rms',np.sqrt(((X-M)**2).mean()),' rms X',np.sqrt((X**2).mean()))
d=np.asarray(A,np.float64)-B; print('seed diff rms',np.sqrt((d**2).mean()), 'corr seeds', np.corrcoef(np.asarray(A).ravel()[::97],np.asarray(B).ravel()[::97])[0,1])
