import numpy as np
R='/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/'
n=dict(np.load(R+'04_SCR_KAJR_NSHF_F_gpu/seg1.npz')); b=dict(np.load(R+'04_SCR_KAJR_BOTH_F_gpu/seg1.npz'))
print('NSHF only:', sorted(set(n)-set(b))); print('BOTH only:', sorted(set(b)-set(n)))
out=dict(n)
for k in set(b)-set(n): out[k]=b[k]
for k in ('n50_raw','log_inv_total'): print(k, b.get(k), n.get(k))
for k in sorted(set(n)&set(b)):
    d=np.max(np.abs(np.asarray(n[k],float)-np.asarray(b[k],float)))
    if d>0.05: print('  differs', k, np.round(n[k],3) if np.size(n[k])<6 else d, np.round(b[k],3) if np.size(b[k])<6 else '')
np.savez('/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/init_fin_KAJR.npz', **out); print('saved', len(out))
