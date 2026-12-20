# 12-19 knife-edge fix (iii): coarse HERR basis (270-km spacing, width 2.5 cells) so no coefficient can steer a single edge cell.
# Same recipe as basis.py/finalize_basis.py (DESK seed-spread PCs, k=12, per-direction sd from seed spread); only sp/wd change.
import numpy as np, pickle, sys
sp, wd = float(sys.argv[1]), float(sys.argv[2]); tag = sys.argv[3]
D='/mnt/e/Datasets/houfin/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_nib_nicomjfa'
m=pickle.load(open(D+'_ens2fp/metadata.pkl','rb')); r,c=np.asarray(m['land_rows']),np.asarray(m['land_cols'])
X=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_seed_decomp.npz'); st,sl,tau=X['stat'],X['slope'],X['tau']
yr=np.asarray(m['years']); ref=(yr>=1996)&(yr<=2025)
cy=np.arange(0,67,sp); cx=np.arange(0,112,sp); CY,CX=np.meshgrid(cy,cx,indexing='ij'); CY,CX=CY.ravel(),CX.ravel()
Phi=np.exp(-.5*((r[:,None]-CY[None])**2+(c[:,None]-CX[None])**2)/wd**2); keep=Phi.max(0)>0.3; Phi=Phi[:,keep]; Phi=Phi/np.sqrt((Phi**2).sum(1,keepdims=True))
P=np.linalg.pinv(Phi,rcond=1e-6); As,Ad=P@st,P@sl
for nm,E,A in (('static',st,As),('drift',sl,Ad)): print(f'{nm} variance captured {((Phi@A)**2).sum()/(E**2).sum():.3f}')
J=np.vstack([As,0.5*Ad]); U,s,Vt=np.linalg.svd(J,full_matrices=False); V=Vt[:12].T
out=dict(Phi=Phi,V=V,tau=tau,tau_ref=tau[ref].mean(),sp=sp,wd=wd,sd_static=(As@V).std(0),sd_drift=(Ad@V).std(0))
print('n_basis',Phi.shape[1],'sd_static',np.round(out['sd_static'],3),'sd_drift',np.round(out['sd_drift'],3))
# per-cell locality: max share of a cell's row carried by one coefficient (1 = one coefficient owns the cell)
print('median max-row-share', float(np.median((Phi**2).max(1))))
np.savez(f'/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis_{tag}.npz',**out)
