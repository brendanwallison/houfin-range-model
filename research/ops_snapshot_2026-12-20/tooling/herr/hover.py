import numpy as np, glob, os
X='E:/Datasets/houfin/grid54/sandbox/FIXATTR/'
fs={'FINDWNS05':'ro_roll_FINDWNS05_F_seg1.npz','FINDW05':'ro_roll_FINDW05_F_seg1.npz','HERRS50':'ro_int_HERRS50_final.npz','HERRS50REL':None,'HERRPIN05':'ro_roll_HERRPIN05_F_seg2.npz','HERR05':'ro_roll_HERR05_F_seg4.npz','HERRS25':'ro_int_HERRS25_final.npz','HERRREL05':'ro_rel_mf1p.npz','HERRREL05m':'ro_rel_mf1m.npz'}
for k,f in fs.items():
    if not f or not os.path.exists(X+f): print(k,'missing',f); continue
    A=np.load(X+f); N=A['Na_grid']+A['Nj_grid']; M=A['mated']
    h=(M>.3)&(M<.9)&(N>1e-5)&(N<.05)   # near the Allee threshold at low density
    run=np.zeros(h.shape[1:],int); best=np.zeros(h.shape[1:],int)
    for t in range(h.shape[0]):
        run=np.where(h[t],run+1,0); best=np.maximum(best,run)
    print('%-11s cells hovering >=10 yr: %4d  >=20 yr: %4d  max run %d yr'%(k,(best>=10).sum(),(best>=20).sum(),best.max()))
