import numpy as np, pickle
D='/mnt/e/Datasets/houfin/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_nib_nicomjfa'
m=pickle.load(open(D+'_ens2fp/metadata.pkl','rb'))
for k,v in m.items():
    s=getattr(v,'shape',None); print(k, type(v).__name__, s if s is not None else (v if len(repr(v))<120 else len(repr(v))))
