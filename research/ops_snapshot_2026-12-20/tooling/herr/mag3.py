import numpy as np, pickle, glob
X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
D='/mnt/e/Datasets/houfin/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_nib_nicomjfa_ens2fp'
yr=np.asarray(pickle.load(open(D+'/metadata.pkl','rb'))['years']); w=yr>=1966
for nm,a,b in [('HERRPIN05','ro_roll_HERRPIN05_F_seg2.npz','ro_noerr_HERRPIN05.npz'),('HERR05','ro_roll_HERR05_F_seg4.npz','ro_noerr_HERR05.npz')]:
    A=np.load(X+a,allow_pickle=True); B=np.load(X+b,allow_pickle=True); print('\n'+nm+' (1966-2025 cell means; with vs without the correction)')
    for f,lab in [('Sa_flat','adult survival'),('Sj_flat','juvenile survival'),('Fmax_flat','fecundity'),('K_flat','capacity')]:
        x=A[f][w].mean(0); y=B[f][w].mean(0)
        if f=='K_flat': x,y=np.log(x),np.log(y); lab+=' (log)'
        d=x-y; print('  %-24s sd across cells %.3f | sd of correction effect %.3f (ratio %.2f) | corr %.3f | median |change| %.3f' % (lab,y.std(),d.std(),d.std()/y.std(),np.corrcoef(x,y)[0,1],np.median(np.abs(d))))
