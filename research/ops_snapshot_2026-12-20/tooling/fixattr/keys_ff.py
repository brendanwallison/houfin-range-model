import numpy as np
for f in ['FINALFIG_FP/cache/MAP.npz','FINALFIG_JR/cache/MAP.npz']:
    D=np.load('/mnt/e/Datasets/houfin/grid54/sandbox/'+f,allow_pickle=True)
    ks=[k for k in D.keys() if any(s in k.lower() for s in ('km','kern','shape','dist','leave'))]
    print(f, ks)
    for k in ks:
        v=np.asarray(D[k]); 
        if v.size<=8: print(' ',k,np.round(v.astype(float).ravel(),3))
