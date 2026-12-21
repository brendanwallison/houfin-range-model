import numpy as np
X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
P=np.load(X+'ro_K02P.npz'); M=np.load(X+'ro_K02M.npz')
a=P['Na_grid'].astype(np.float64); b=M['Na_grid'].astype(np.float64)
T=a.shape[0]
print('t  totalP  totalM  reldiff_total  n_cells(N>1e-2)  max_rel(N>1e-2)  where')
for t in list(range(0,T,6))+[T-1]:
    m=np.maximum(a[t],b[t])>1e-2; r=np.abs(a[t]-b[t])/np.maximum(np.maximum(a[t],b[t]),1e-30)
    w=np.unravel_index(np.argmax(np.where(m,r,0)),a[t].shape) if m.any() else None
    print(t, round(a[t].sum(),3), round(b[t].sum(),3), f"{abs(a[t].sum()-b[t].sum())/max(b[t].sum(),1e-30):.2e}", int(m.sum()), f"{(r[m].max() if m.any() else 0):.3f}", w)
# where is cell (8,19); timeline of it
print('cell(8,19):', [ (t, round(a[t,8,19],3), round(b[t,8,19],3)) for t in range(55,90,3)])
mt=P['mated'].astype(np.float32); mm=M['mated'].astype(np.float32)
print('mated(8,19):', [ (t, round(float(mt[t,8,19]),3), round(float(mm[t,8,19]),3)) for t in range(55,90,3)])
