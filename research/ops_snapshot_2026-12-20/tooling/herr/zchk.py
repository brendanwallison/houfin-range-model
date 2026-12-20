import numpy as np, pickle, glob, os
D='/mnt/e/Datasets/houfin/grid54/inputs_shape/J200_established1951_vlFA_nativeMX_v2_nib_nicomjfa'
m=pickle.load(open(D+'_ens2fp/metadata.pkl','rb'))
ks=[k for k in m if 'Z' in k or 'shape' in k.lower() or 'dim' in k.lower()]
print(type(m), len(m)); print({k:(m[k] if not hasattr(m[k],'shape') else m[k].shape) for k in ks if not isinstance(m[k],(dict,list)) or len(str(m[k]))<200})
for s in ['_ens2fp','_seed1_rfpers','_seed2_rfpers','_ens2_rfpers']:
    f=glob.glob(D+s+'/Z_gathered_*.dat'); print(s, [os.path.getsize(x) for x in f])
