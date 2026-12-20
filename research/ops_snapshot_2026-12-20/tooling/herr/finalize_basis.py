import numpy as np
f='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis.npz'; d=dict(np.load(f))
V=d['V'][:, :12]; d['sd_static']=(d['As']@V).std(0); d['sd_drift']=(d['Ad']@V).std(0); d['V']=V
d.pop('As'); d.pop('Ad'); np.savez('/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/herr_basis_k12.npz',**d)
print({k:np.shape(v) for k,v in d.items()}, 'tau_ref', float(d['tau_ref']))
