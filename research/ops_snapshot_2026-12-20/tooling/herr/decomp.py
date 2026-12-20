import numpy as np, glob, pickle
D='/mnt/e/Datasets/houfin/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_nib_nicomjfa'
L=lambda s: np.asarray(np.memmap(glob.glob(D+s+'/Z_gathered_*.dat')[0],dtype=np.float32,mode='r').reshape(124,4318,64),np.float64)
A,B=L('_seed1_rfpers'),L('_seed2_rfpers'); E=L('_ens2fp')
m=pickle.load(open(D+'_ens2fp/metadata.pkl','rb')); yr=np.asarray(m['years']); r,c=m['land_rows'],m['land_cols']
e=(A-B)/2.0            # error of the 2-seed mean if seeds are independent draws around truth: sd(e) = sd(seed err)/sqrt2
tau=(yr-yr.mean())/(yr.max()-yr.min())
stat=e.mean(0)                               # (N,M)
slope=np.einsum('t,tnm->nm',tau,e-stat)/np.sum(tau**2)
resid=e-stat-tau[:,None,None]*slope
tot=(e**2).mean(); print('years',yr.min(),yr.max())
print('share of seed-error variance: static %.3f  drift %.3f  year-to-year %.3f' % ((stat**2).mean()/tot, ((tau[:,None,None]*slope)**2).mean()/tot, (resid**2).mean()/tot))
print('rms per cell ||e|| over M: total %.4f static %.4f drift(at tau=+-.5) %.4f' % (np.sqrt((e**2).sum(-1).mean()), np.sqrt((stat**2).sum(-1).mean()), np.sqrt(((0.5*slope)**2).sum(-1).mean())))
Ze=E.mean(0); print('rms ||Z cell-mean - continental mean|| %.4f' % np.sqrt(((Ze-Ze.mean(0))**2).sum(-1).mean()))
# spatial smoothness: gaussian smoothing sigma ~ 1.5 cells (~80 km) and 2.5 cells (~135 km) on the grid
from scipy.ndimage import gaussian_filter
lm=np.zeros((67,112)); lm[r,c]=1
def sm(v,s):
    g=np.zeros((67,112)); g[r,c]=v; num=gaussian_filter(g,s); den=gaussian_filter(lm,s); return (num/np.maximum(den,1e-9))[r,c]
for s in (1.5,2.5):
    ss=np.stack([sm(stat[:,j],s) for j in range(64)],1); sd=np.stack([sm(slope[:,j],s) for j in range(64)],1)
    print('sigma %.1f cells: static variance kept %.3f, drift kept %.3f' % (s,(ss**2).sum()/(stat**2).sum(),(sd**2).sum()/(slope**2).sum()))
# PCA of static error and of drift
for nm,X in (('static',stat),('drift',slope)):
    sv=np.linalg.svd(X-X.mean(0),compute_uv=False)**2; cs=np.cumsum(sv)/sv.sum(); print(nm,'PCs for 80/90/95%%:',[int(np.searchsorted(cs,q))+1 for q in (.8,.9,.95)], 'mean share %.3f'%((X.mean(0)**2).sum()*len(X)/(X**2).sum()))
np.savez('/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_seed_decomp.npz',stat=stat,slope=slope,tau=tau)
