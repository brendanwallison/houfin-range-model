import numpy as np
F='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
A={'CORR':'ro_ro_CORR.npz','FIN':'ro_roll_FIN_F_seg1.npz','FINDW':'ro_roll_FINDW_F_seg2.npz'}
L={k:np.load(F+v,allow_pickle=True) for k,v in A.items()}
ks=[k for k in L['FINDW'].keys() if k.startswith('s__') and any(s in k for s in ('leave','depart','km'))]
for k in ks:
    row=[]
    for a in A:
        try: v=np.asarray(L[a][k],float); row.append(np.array2string(v.ravel()[:6],precision=3))
        except Exception as e: row.append('NA')
    print(k,' | '.join(row))
