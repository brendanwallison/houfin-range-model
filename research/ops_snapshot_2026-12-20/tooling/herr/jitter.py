# 12-20: year-to-year roughness of the vital-rate fields (split on vs split off). jitter = sd over years of
# (log x_t - 11-yr running mean of log x), per cell; also total change (mean 2011-25 minus 1901-15).
import numpy as np
X='/mnt/e/Datasets/houfin/grid54/sandbox/FIXATTR/'
runs=[('coarse, split on (K02 F seg2)','HERRC270K02_F_seg2'),('scale .1, split on (S10 F seg5)','HERRC270S10_F_seg5'),
      ('split off (SPL0 F seg1)','HERRC270SPL0_F_seg1'),('four-field split off (SPL0K02 F seg2)','HERRC270SPL0K02_F_seg2'),('learned k, split off (VK2 seg1)','HERRC270K02VK2_F_seg1')]
def rm(a,w=11):
    k=np.ones(w)/w; p=np.pad(a,((w//2,w//2),(0,0)),mode='edge'); return np.stack([np.convolve(p[:,j],k,'valid') for j in range(a.shape[1])],1)
for lab,t in runs:
    z=np.load(X+f'ro_roll_{t}.npz'); out=[]
    for f in ('Fmax_flat','Sa_flat','Sj_flat','K_flat'):
        a=np.log(np.maximum(z[f],1e-12)); a=a[:, np.isfinite(a).all(0)]
        j=(a-rm(a)).std(0); ch=np.abs(a[-15:].mean(0)-a[:15].mean(0))
        out.append(f"{f[:-5]} jit {np.median(j):.4f}/{np.percentile(j,95):.4f} chg {np.median(ch):.3f}")
    print(f"{lab:42s}", ' | '.join(out))
