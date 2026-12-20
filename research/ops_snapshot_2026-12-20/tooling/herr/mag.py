import numpy as np, glob, pickle, sys
D='/mnt/e/Datasets/houfin/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_nib_nicomjfa_ens2fp'
Z=np.asarray(np.memmap(glob.glob(D+'/Z_gathered_*.dat')[0],dtype=np.float32,mode='r').reshape(124,4318,64),np.float64)
yr=np.asarray(pickle.load(open(D+'/metadata.pkl','rb'))['years'])
b=np.load('/mnt/c/Users/brend/AppData/Local/Temp/claude/23b2334d1d63b197/1d135948-c54f-4d07-94f0-cc6b964cfcd5/scratchpad/herr_basis_k12.npz')
Phi,V,tau,tref,sds,sdd=b['Phi'],b['V'],b['tau'],float(b['tau_ref']),b['sd_static'],b['sd_drift']
w=(yr>=1966)
Zbar=Z[w].mean(0); spat=Zbar-Zbar.mean(0); temp=Z[w]-Zbar
rms=lambda X: np.sqrt((X**2).sum(-1).mean())
print('years',yr.min(),yr.max(),'| Z (1966-2025): spatial rms ||cell mean - continental|| %.3f ; within-cell temporal rms %.3f' % (rms(spat), rms(temp)))
def fc(s,dev): return [s+dev[:,j] for j in range(dev.shape[1])]
for nm,f,sc in [('HERRPIN05','/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_HERRPIN05_F_gpu/seg2.npz',1.0),('HERR05','/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_HERR05_F_gpu/seg4.npz',1.0),('HERRS50','/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/interim/HERRS50_final.npz',0.5)]:
    p=np.load(f); a=p['herr_a_raw']*sc*sds; g=p['herr_g_raw']*sc*sdd
    S=Phi@(a@V.T); G=Phi@(g@V.T); dZ=S[None]+tau[w][:,None,None]*G
    dZbar=dZ.mean(0); dtemp=dZ-dZbar
    print('\n%s: correction rms ||dZ|| static part %.3f, drift over 1966-2025 (within-cell) %.3f, total %.3f' % (nm, rms(S), rms(dtemp), np.sqrt((dZ**2).sum(-1).mean())))
    print('   ratio to Z: static/spatial %.2f ; drift/temporal %.2f' % (rms(dZbar-dZbar.mean(0))/rms(spat), rms(dtemp)/rms(temp)))
    s=p['manifold_factor'][:,0]; dev=p['field_corr_deviation']
    for lab,c in zip(['Sa','Fmax','K','Sj'],fc(s,dev)):
        H=spat@c; dH=(dZbar-dZbar.mean(0))@c; Ht=(temp@c); dHt=dtemp@c
        r=np.corrcoef(H,H+dH)[0,1]
        print('   %-4s habitat score: sd across cells H %.3f, correction %.3f (ratio %.2f), corr(H, H+corr) %.3f | temporal sd H %.3f, drift corr %.3f (ratio %.2f)' % (lab,H.std(),dH.std(),dH.std()/H.std(),r,Ht.std(),dHt.std(),dHt.std()/Ht.std()))
