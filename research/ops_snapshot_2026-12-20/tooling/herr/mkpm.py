import numpy as np, sys
src='/mnt/e/Datasets/houfin/grid54/sandbox/ROLL/04_SCR_KAJR_HERRC270SPL0K02_F_gpu/seg2.npz'
z=dict(np.load(src)); mf=z['manifold_factor']; print('manifold_factor', mf.shape)
for sg,nm in ((1,'P'),(-1,'M')):
    w=dict(z); a=np.array(mf,dtype=np.float64).copy(); a.reshape(-1)[2]+=sg*1e-5; w['manifold_factor']=a.astype(mf.dtype)
    np.savez(f'/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/k02_mf2{nm}.npz', **w)
print('ok', mf.dtype)
