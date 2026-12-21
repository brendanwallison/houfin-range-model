import numpy as np
X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
P=np.load(X+'ro_K02P.npz'); M=np.load(X+'ro_K02M.npz')
print('objective P-M', float(P['objective'])-float(M['objective']))
for k in ('Na_grid','Nj_grid','K_flat'):
    a=P[k].astype(np.float64); b=M[k].astype(np.float64); print(k, a.shape)
    d=np.abs(a-b); s=np.maximum(np.abs(a),np.abs(b))
    rel=np.where(s>0, d/np.maximum(s,1e-30), 0)
    zflip=((a==0)!=(b==0))
    T=a.shape[0]; yrs=np.arange(T)
    print(' cells with rel diff > 1e-2:', int((rel>1e-2).sum()), ' one side exactly 0:', int(zflip.sum()))
    t_idx=np.where((rel>1e-2).any(axis=tuple(range(1,a.ndim))))[0]
    print(' time indices affected:', t_idx[:15], '...', len(t_idx))
    if zflip.any():
        ii=np.argwhere(zflip)[:10]; print(' zero flips (t, cell...) and nonzero value:', [(tuple(i), float(max(a[tuple(i)],b[tuple(i)]))) for i in ii])
    small=s[(s>0)]; print(' smallest nonzero values:', np.sort(small)[:5])
    big=np.argsort(-d.ravel())[:5]; print(' largest abs diffs:', [(np.unravel_index(j,a.shape), float(a.ravel()[j]), float(b.ravel()[j])) for j in big])
