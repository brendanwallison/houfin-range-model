import numpy as np
F='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
A={'CORR':'ro_ro_CORR.npz','FIN':'ro_roll_FIN_F_seg1.npz','FINDW':'ro_roll_FINDW_F_seg2.npz'}
L={k:np.load(F+v,allow_pickle=True) for k,v in A.items()}
ks=[k for k in L['FINDW'].keys() if k.startswith('s__') and any(s in k for s in ('shape','self','share','natk','tail','q9','frac'))]
for k in ks:
    print(k,' | '.join(np.array2string(np.asarray(L[a][k],float).ravel()[:6],precision=3) if k in L[a] else 'NA' for a in A))
R='/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/'
for a,f in [('FIN','04_SCR_KAJR_FIN_F_gpu/seg1.npz'),('FINDW','04_SCR_KAJR_FINDW_F_gpu/seg2.npz')]:
    p=np.load(R+f); print(a,{k:np.round(np.asarray(p[k],float).ravel(),3) for k in p.keys() if k.startswith('natk') or k.startswith('lk_')})
