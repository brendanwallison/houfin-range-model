# HERR prior from DESK seed spread (independent community data): RBF basis + PCs of seed error
import numpy as np, pickle
D='/mnt/e/Datasets/houfin/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_nib_nicomjfa'
m=pickle.load(open(D+'_ens2fp/metadata.pkl','rb')); r,c=np.asarray(m['land_rows']),np.asarray(m['land_cols'])
X=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_seed_decomp.npz'); st,sl,tau=X['stat'],X['slope'],X['tau']
yr=np.asarray(m['years']); ref=(yr>=1996)&(yr<=2025)
for sp,wd in ((2.5,1.25),(2.0,1.0),(3.0,1.5)):
    cy=np.arange(0,67,sp); cx=np.arange(0,112,sp); CY,CX=np.meshgrid(cy,cx,indexing='ij'); CY,CX=CY.ravel(),CX.ravel()
    d2=(r[:,None]-CY[None])**2+(c[:,None]-CX[None])**2; Phi=np.exp(-.5*d2/wd**2)
    keep=Phi.max(0)>0.3; Phi=Phi[:,keep]                          # centres within reach of land
    Phi=Phi/np.sqrt((Phi**2).sum(1,keepdims=True))                # unit-norm rows: per-cell variance = coeff variance
    P=np.linalg.pinv(Phi, rcond=1e-6)
    for nm,E in (('static',st),('drift',sl)):
        Ec=Phi@(P@E); print(f'spacing {sp} cells ({sp*54:.0f} km) width {wd}: n_basis {Phi.shape[1]}  {nm} variance captured {(Ec**2).sum()/(E**2).sum():.3f}')
# PCs of the joint error (static + drift at tau=.5) projected on the 2.5 basis
sp,wd=2.5,1.25
cy=np.arange(0,67,sp); cx=np.arange(0,112,sp); CY,CX=np.meshgrid(cy,cx,indexing='ij'); CY,CX=CY.ravel(),CX.ravel()
Phi=np.exp(-.5*((r[:,None]-CY[None])**2+(c[:,None]-CX[None])**2)/wd**2); keep=Phi.max(0)>0.3; Phi=Phi[:,keep]; Phi=Phi/np.sqrt((Phi**2).sum(1,keepdims=True))
P=np.linalg.pinv(Phi,rcond=1e-6); As,Ad=P@st,P@sl                 # basis coefficients (nb, M)
J=np.vstack([As,0.5*Ad]); U,s,Vt=np.linalg.svd(J,full_matrices=False); cs=np.cumsum(s**2)/np.sum(s**2)
print('joint PCs for 70/80/90%:',[int(np.searchsorted(cs,q))+1 for q in (.7,.8,.9)])
for k in (4,6,8,12):
    V=Vt[:k].T                                                    # (M,k)
    ps=(As@V).std(0); pd=(Ad@V).std(0)
    print(f'k={k}: static captured {((Phi@As@V@V.T)**2).sum()/(st**2).sum():.3f} drift captured {((Phi@Ad@V@V.T)**2).sum()/(sl**2).sum():.3f}  coef sd static {np.round(ps,3)}  drift {np.round(pd,3)}')
np.savez('/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis.npz',Phi=Phi,V=Vt[:12].T,As=As,Ad=Ad,tau=tau,tau_ref=tau[ref].mean(),sp=sp,wd=wd)
