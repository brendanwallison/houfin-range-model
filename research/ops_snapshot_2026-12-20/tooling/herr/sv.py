import numpy as np, glob
F='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
X=np.load(F+'herr_seed_decomp.npz'); print({k:X[k].shape for k in X.files})
for t in ['k12','c270']:
    B=np.load(F+f'herr_basis_{t}.npz'); print(t,{k:B[k].shape for k in B.files}, 'tau range',B['tau'].min().round(3),B['tau'].max().round(3),'ref',float(B['tau_ref']))
print(glob.glob('/mnt/e/Datasets/houfin/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_nib_nicomjfa_ens2fp/*')[:30])
